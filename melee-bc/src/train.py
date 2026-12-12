"""Training, validation metrics, checkpointing, and single-replay overfit sanity check."""

from __future__ import annotations

import argparse
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.constants import BUTTON_NAMES
from src.dataset import MeleeSequenceStore, create_dataloader, iter_sequence_batches
from src.manifest import load_config
from src.model import MeleeBCModel, build_model


def compute_loss(
    outputs: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    loss_weights: Dict[str, float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    main_logits = outputs["main_logits"].reshape(-1, outputs["main_logits"].shape[-1])
    cstick_logits = outputs["cstick_logits"].reshape(-1, outputs["cstick_logits"].shape[-1])
    btn_logits = outputs["button_logits"].reshape(-1, outputs["button_logits"].shape[-1])

    tgt_main = targets["main"].reshape(-1)
    tgt_cstick = targets["cstick"].reshape(-1)
    tgt_btn = targets["buttons"].reshape(-1, btn_logits.shape[-1])

    loss_main = F.cross_entropy(main_logits, tgt_main)
    loss_cstick = F.cross_entropy(cstick_logits, tgt_cstick)
    loss_buttons = F.binary_cross_entropy_with_logits(btn_logits, tgt_btn)
    total_loss = (
        float(loss_weights["main"]) * loss_main
        + float(loss_weights["cstick"]) * loss_cstick
        + float(loss_weights["buttons"]) * loss_buttons
    )
    return total_loss, loss_main, loss_cstick, loss_buttons


def _autocast_ctx(device: torch.device):
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype)
    return nullcontext()


def _move_batch(
    window: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    non_blocking = device.type == "cuda"
    w = {k: v.to(device, non_blocking=non_blocking) for k, v in window.items()}
    t = {k: v.to(device, non_blocking=non_blocking) for k, v in targets.items()}
    return w, t


def _run_train_batches(
    model: MeleeBCModel,
    optimizer: torch.optim.Optimizer,
    batch_iter: Iterable[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]],
    device: torch.device,
    loss_weights: Dict[str, float],
    grad_clip: float,
    return_seq: bool,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, float]:
    model.train()
    total_samples = 0
    sum_total = 0.0
    sum_main = 0.0
    sum_cstick = 0.0
    sum_buttons = 0.0

    for window, targets in batch_iter:
        w, t = _move_batch(window, targets, device)
        bsz = int(t["main"].numel())
        optimizer.zero_grad(set_to_none=True)

        with _autocast_ctx(device):
            outputs = model(
                w["cont"],
                w["self_action"],
                w["opp_action"],
                w["stage_idx"],
                return_seq=return_seq,
            )
            loss, l_main, l_cstick, l_btn = compute_loss(outputs, t, loss_weights)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        total_samples += bsz
        sum_total += float(loss.item()) * bsz
        sum_main += float(l_main.item()) * bsz
        sum_cstick += float(l_cstick.item()) * bsz
        sum_buttons += float(l_btn.item()) * bsz

    denom = max(total_samples, 1)
    return {
        "train_loss_total": sum_total / denom,
        "train_loss_main": sum_main / denom,
        "train_loss_cstick": sum_cstick / denom,
        "train_loss_buttons": sum_buttons / denom,
    }


def train_epochs(
    model: MeleeBCModel,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    config: Dict[str, Any],
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, float]:
    loss_weights = config["train"]["loss_weights"]
    grad_clip = float(config["train"]["grad_clip_norm"])
    metrics: Dict[str, float] = {}
    for _ in range(int(epochs)):
        metrics = _run_train_batches(
            model=model,
            optimizer=optimizer,
            batch_iter=loader,
            device=device,
            loss_weights=loss_weights,
            grad_clip=grad_clip,
            return_seq=False,
            scaler=scaler,
        )
    return metrics


def train_gru_steps(
    model: MeleeBCModel,
    optimizer: torch.optim.Optimizer,
    store: MeleeSequenceStore,
    device: torch.device,
    config: Dict[str, Any],
    scaler: Optional[torch.amp.GradScaler] = None,
    max_steps_override: Optional[int] = None,
) -> Dict[str, float]:
    tcfg = config["train"]
    loss_weights = tcfg["loss_weights"]
    grad_clip = float(tcfg["grad_clip_norm"])
    bsz = int(tcfg.get("gru_batch_size", 64))
    max_steps = max_steps_override if max_steps_override is not None else tcfg.get("max_steps_per_batch", 300)
    max_steps_int = int(max_steps) if max_steps is not None else None

    if max_steps_int is not None:
        return _run_train_batches(
            model=model,
            optimizer=optimizer,
            batch_iter=iter_sequence_batches(store, batch_size=bsz, shuffle=True, max_steps=max_steps_int),
            device=device,
            loss_weights=loss_weights,
            grad_clip=grad_clip,
            return_seq=True,
            scaler=scaler,
        )

    epochs = int(tcfg.get("epochs_per_batch", 2))
    metrics: Dict[str, float] = {}
    for _ in range(epochs):
        metrics = _run_train_batches(
            model=model,
            optimizer=optimizer,
            batch_iter=iter_sequence_batches(store, batch_size=bsz, shuffle=True, max_steps=None),
            device=device,
            loss_weights=loss_weights,
            grad_clip=grad_clip,
            return_seq=True,
            scaler=scaler,
        )
    return metrics


@torch.no_grad()
def _evaluate_batches(
    model: MeleeBCModel,
    batch_iter: Iterable[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]],
    device: torch.device,
    loss_weights: Dict[str, float],
    return_seq: bool,
) -> Dict[str, float]:
    model.eval()
    total_samples = 0
    sum_total = 0.0
    sum_main = 0.0
    sum_cstick = 0.0
    sum_buttons = 0.0

    main_correct_all = 0
    main_correct_non_neutral = 0
    main_total_non_neutral = 0

    n_btns = len(BUTTON_NAMES)
    tp = torch.zeros(n_btns, dtype=torch.int64)
    fp = torch.zeros(n_btns, dtype=torch.int64)
    fn = torch.zeros(n_btns, dtype=torch.int64)

    for window, targets in batch_iter:
        w, t = _move_batch(window, targets, device)
        bsz = int(t["main"].numel())

        with _autocast_ctx(device):
            outputs = model(
                w["cont"],
                w["self_action"],
                w["opp_action"],
                w["stage_idx"],
                return_seq=return_seq,
            )
            loss, l_main, l_cstick, l_btn = compute_loss(outputs, t, loss_weights)

        total_samples += bsz
        sum_total += float(loss.item()) * bsz
        sum_main += float(l_main.item()) * bsz
        sum_cstick += float(l_cstick.item()) * bsz
        sum_buttons += float(l_btn.item()) * bsz

        pred_main = outputs["main_logits"].reshape(-1, outputs["main_logits"].shape[-1]).argmax(dim=-1)
        tgt_main = t["main"].reshape(-1)
        main_correct_all += int((pred_main == tgt_main).sum().item())

        non_neutral_mask = tgt_main != 0
        nn_count = int(non_neutral_mask.sum().item())
        if nn_count > 0:
            main_total_non_neutral += nn_count
            main_correct_non_neutral += int((pred_main[non_neutral_mask] == tgt_main[non_neutral_mask]).sum().item())

        btn_logits_flat = outputs["button_logits"].reshape(-1, n_btns)
        tgt_btn_flat = t["buttons"].reshape(-1, n_btns)
        pred_btn = (torch.sigmoid(btn_logits_flat) >= 0.5).cpu()
        tgt_btn = (tgt_btn_flat >= 0.5).cpu()
        tp += (pred_btn & tgt_btn).sum(dim=0)
        fp += (pred_btn & ~tgt_btn).sum(dim=0)
        fn += (~pred_btn & tgt_btn).sum(dim=0)

    denom = max(total_samples, 1)
    f1_denom = 2 * tp + fp + fn
    per_btn_f1 = torch.where(
        f1_denom > 0,
        (2.0 * tp.float()) / f1_denom.float(),
        torch.zeros_like(f1_denom, dtype=torch.float32),
    )
    macro_f1 = float(per_btn_f1.mean().item())

    return {
        "val_loss_total": sum_total / denom,
        "val_loss_main": sum_main / denom,
        "val_loss_cstick": sum_cstick / denom,
        "val_loss_buttons": sum_buttons / denom,
        "val_main_acc_all": main_correct_all / denom,
        "val_main_acc_non_neutral": (
            (main_correct_non_neutral / main_total_non_neutral) if main_total_non_neutral > 0 else 0.0
        ),
        "val_button_macro_f1": macro_f1,
    }


def evaluate(
    model: MeleeBCModel,
    loader: DataLoader,
    device: torch.device,
    config: Dict[str, Any],
) -> Dict[str, float]:
    return _evaluate_batches(
        model=model,
        batch_iter=loader,
        device=device,
        loss_weights=config["train"]["loss_weights"],
        return_seq=False,
    )


def evaluate_gru(
    model: MeleeBCModel,
    store: MeleeSequenceStore,
    device: torch.device,
    config: Dict[str, Any],
) -> Dict[str, float]:
    bsz = int(config["train"].get("gru_batch_size", 64))
    return _evaluate_batches(
        model=model,
        batch_iter=iter_sequence_batches(store, batch_size=bsz, shuffle=False),
        device=device,
        loss_weights=config["train"]["loss_weights"],
        return_seq=True,
    )


def save_checkpoint(
    path: Path,
    model: MeleeBCModel,
    optimizer: Optional[torch.optim.Optimizer],
    config: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "config": config,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra is not None:
        payload.update(extra)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: Path,
    model: MeleeBCModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


def run_overfit_sanity(
    shard_path: Path,
    config: Dict[str, Any],
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(config["train"]["weight_decay"]),
    )
    trunk_type = str(config["model"].get("trunk", "mlp")).lower()

    last_metrics: Dict[str, float] = {}
    if trunk_type == "gru":
        seq_len = int(config["model"].get("seq_len", 64))
        store = MeleeSequenceStore([shard_path], seq_len=seq_len)
        gru_bsz = min(batch_size, 32)
        steps_per_epoch = max(35, len(store.all_valid_starts) // (gru_bsz * 4))
        for epoch in range(1, epochs + 1):
            tr = _run_train_batches(
                model=model,
                optimizer=optimizer,
                batch_iter=iter_sequence_batches(store, batch_size=gru_bsz, shuffle=True, max_steps=steps_per_epoch),
                device=device,
                loss_weights=config["train"]["loss_weights"],
                grad_clip=float(config["train"]["grad_clip_norm"]),
                return_seq=True,
            )
            if epoch in (1, 5, 10, 20, epochs):
                ev = evaluate_gru(model, store, device, config)
                last_metrics = {**tr, **ev}
                print(
                    f"[GRU] Epoch {epoch:2d}/{epochs} | "
                    f"train_loss={tr['train_loss_total']:.4f} | "
                    f"eval_loss={ev['val_loss_total']:.4f} | "
                    f"main_acc_nn={ev['val_main_acc_non_neutral']:.4f} | "
                    f"btn_macro_f1={ev['val_button_macro_f1']:.4f}"
                )
        return last_metrics

    context_frames = int(config["model"]["context_frames"])
    loader = create_dataloader(
        [shard_path],
        context_frames=context_frames,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    eval_loader = create_dataloader(
        [shard_path],
        context_frames=context_frames,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    for epoch in range(1, epochs + 1):
        tr = train_epochs(model, optimizer, loader, device, epochs=1, config=config)
        if epoch in (1, 5, 10, 20, epochs):
            ev = evaluate(model, eval_loader, device, config)
            last_metrics = {**tr, **ev}
            print(
                f"[MLP] Epoch {epoch:2d}/{epochs} | "
                f"train_loss={tr['train_loss_total']:.4f} | "
                f"eval_loss={ev['val_loss_total']:.4f} | "
                f"main_acc_nn={ev['val_main_acc_non_neutral']:.4f} | "
                f"btn_macro_f1={ev['val_button_macro_f1']:.4f}"
            )
    return last_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train / overfit sanity check for Melee BC.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.yaml")
    parser.add_argument("--overfit-shard", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    shard_path = args.overfit_shard if args.overfit_shard.is_absolute() else (config_path.parent / args.overfit_shard)
    metrics = run_overfit_sanity(
        shard_path=shard_path,
        config=config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    if metrics["val_main_acc_non_neutral"] <= 0.85 or metrics["val_button_macro_f1"] <= 0.85:
        raise SystemExit(f"Overfit gate failed: {metrics}")
    print("Overfit gate PASSED!")


if __name__ == "__main__":
    main()
