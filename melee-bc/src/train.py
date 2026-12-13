"""Training, full-shard cosine-decay training, validation metrics, checkpointing, and overfit sanity check."""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.constants import BUTTON_NAMES
from src.dataset import MeleeSequenceStore, create_dataloader, iter_sequence_batches
from src.manifest import load_config, resolve_project_paths
from src.model import MeleeBCModel, build_model

FULL_TRAIN_HEADER = [
    "epoch",
    "lr",
    "train_loss_total",
    "train_loss_main",
    "train_loss_cstick",
    "train_loss_buttons",
    "val_loss_total",
    "val_loss_main",
    "val_loss_cstick",
    "val_loss_buttons",
    "val_main_acc_all",
    "val_main_acc_non_neutral",
    "val_button_macro_f1",
    "elapsed_sec",
]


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


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    base_lr: float,
    min_lr: float = 3e-5,
    warmup_frac: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(1, int(total_steps * float(warmup_frac)))
    min_ratio = max(float(min_lr) / max(float(base_lr), 1e-12), 0.0)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.01 + 0.99 * (float(step + 1) / float(warmup_steps))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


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
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    log_every: int = 0,
) -> Dict[str, float]:
    model.train()
    total_samples = 0
    sum_total = 0.0
    sum_main = 0.0
    sum_cstick = 0.0
    sum_buttons = 0.0

    t0 = time.monotonic()
    for step_idx, (window, targets) in enumerate(batch_iter, start=1):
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

        if scheduler is not None:
            scheduler.step()

        total_samples += bsz
        sum_total += float(loss.item()) * bsz
        sum_main += float(l_main.item()) * bsz
        sum_cstick += float(l_cstick.item()) * bsz
        sum_buttons += float(l_btn.item()) * bsz

        if log_every > 0 and step_idx % log_every == 0:
            cur_lr = optimizer.param_groups[0]["lr"]
            elapsed = time.monotonic() - t0
            print(
                f"  step {step_idx:5d} | lr={cur_lr:.2e} | "
                f"running_loss={sum_total / max(total_samples, 1):.4f} | {elapsed:.1f}s"
            )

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
            batch_iter=iter_sequence_batches(store, batch_size=bsz, shuffle=True, max_steps=None, random_phase=True),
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


def run_full_train(
    config: Dict[str, Any],
    project_root: Path,
    epochs: int,
    resume_path: Optional[Path] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    min_lr: Optional[float] = None,
    warmup_frac: Optional[float] = None,
    metrics_csv_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Train across ALL accumulated train shards for full epochs with linear warmup + cosine LR decay."""
    paths = resolve_project_paths(config, project_root)
    train_shard_paths = sorted(paths["train_shards_dir"].glob("batch_*.pt"))
    val_shard_paths = sorted(paths["val_shards_dir"].glob("val_*.pt"))
    if not train_shard_paths or not val_shard_paths:
        raise RuntimeError("Full train requires both train and val shards to be present.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    best_val_loss = float("inf")

    if resume_path is not None and resume_path.exists():
        ckpt = load_checkpoint(resume_path, model, optimizer=None, map_location=device)
        prev_val = ckpt.get("val_metrics", {}).get("val_loss_total")
        if prev_val is not None:
            best_val_loss = float(prev_val)
        print(f"Loaded weights from {resume_path} (starting best_val_loss={best_val_loss:.4f})")

    tcfg = config["train"]
    base_lr = float(lr if lr is not None else tcfg["lr"])
    target_min_lr = float(min_lr if min_lr is not None else tcfg.get("min_lr", 3e-5))
    w_frac = float(warmup_frac if warmup_frac is not None else tcfg.get("warmup_frac", 0.05))
    bsz = int(batch_size if batch_size is not None else tcfg.get("full_train_batch_size", 128))
    seq_len = int(config["model"].get("seq_len", 64))
    loss_weights = tcfg["loss_weights"]
    grad_clip = float(tcfg["grad_clip_norm"])

    train_store = MeleeSequenceStore(train_shard_paths, seq_len=seq_len)
    val_store = MeleeSequenceStore(val_shard_paths, seq_len=seq_len)
    steps_per_epoch = math.ceil(int(train_store.non_overlapping_starts.shape[0]) / bsz)
    total_steps = steps_per_epoch * int(epochs)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(tcfg["weight_decay"]),
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        base_lr=base_lr,
        min_lr=target_min_lr,
        warmup_frac=w_frac,
    )
    use_fp16_scaler = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if device.type == "cuda" else None

    csv_path = metrics_csv_path or (paths["state_dir"] / "full_train_metrics.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()

    best_ckpt = paths["checkpoints_dir"] / "best.pt"
    latest_ckpt = paths["checkpoints_dir"] / "latest.pt"

    print(
        f"Full-train starting: shards={len(train_shard_paths)} ({train_store.total_frames:,} frames), "
        f"val={val_store.non_overlapping_frames:,} frames, epochs={epochs}, "
        f"bsz={bsz}, seq_len={seq_len}, steps/epoch~{steps_per_epoch}, lr={base_lr:.1e}->{target_min_lr:.1e}"
    )

    last_val: Dict[str, float] = {}
    for epoch in range(1, int(epochs) + 1):
        ep_t0 = time.monotonic()
        tr = _run_train_batches(
            model=model,
            optimizer=optimizer,
            batch_iter=iter_sequence_batches(train_store, batch_size=bsz, shuffle=True, max_steps=None, random_phase=True),
            device=device,
            loss_weights=loss_weights,
            grad_clip=grad_clip,
            return_seq=True,
            scaler=scaler,
            scheduler=scheduler,
            log_every=500,
        )
        ev = evaluate_gru(model, val_store, device, config)
        elapsed = round(time.monotonic() - ep_t0, 1)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        last_val = {**tr, **ev}

        improved = ev["val_loss_total"] < best_val_loss
        if improved:
            best_val_loss = float(ev["val_loss_total"])
            save_checkpoint(
                best_ckpt,
                model=model,
                optimizer=None,
                config=config,
                extra={"epoch": epoch, "val_metrics": ev},
            )
        save_checkpoint(
            latest_ckpt,
            model=model,
            optimizer=optimizer,
            config=config,
            extra={"epoch": epoch, "val_metrics": ev, "best_val_loss": best_val_loss},
        )

        row = {"epoch": epoch, "lr": cur_lr, **tr, **ev, "elapsed_sec": elapsed}
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FULL_TRAIN_HEADER)
            if write_header:
                writer.writeheader()
                write_header = False
            writer.writerow({k: row[k] for k in FULL_TRAIN_HEADER})

        star = " *BEST*" if improved else ""
        print(
            f"[Full Epoch {epoch:2d}/{epochs}] lr={cur_lr:.2e} | "
            f"train_loss={tr['train_loss_total']:.4f} | val_loss={ev['val_loss_total']:.4f} | "
            f"main_acc_all={ev['val_main_acc_all']:.4f} | main_acc_nn={ev['val_main_acc_non_neutral']:.4f} | "
            f"btn_f1={ev['val_button_macro_f1']:.4f} | {elapsed:.1f}s{star}"
        )

    return last_val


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
    parser = argparse.ArgumentParser(description="Train / full-train / overfit sanity check for Melee BC.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.yaml")
    parser.add_argument("--full-train", action="store_true", help="Train full epochs across all accumulated shards.")
    parser.add_argument("--overfit-shard", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint weights to initialize from.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-frac", type=float, default=None)
    parser.add_argument("--metrics-out", type=Path, default=None)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    project_root = config_path.parent

    if args.full_train:
        epochs = int(args.epochs if args.epochs is not None else config["train"].get("full_train_epochs", 5))
        resume = None
        if args.resume is not None:
            resume = args.resume if args.resume.is_absolute() else (project_root / args.resume)
        metrics_out = None
        if args.metrics_out is not None:
            metrics_out = args.metrics_out if args.metrics_out.is_absolute() else (project_root / args.metrics_out)
        run_full_train(
            config=config,
            project_root=project_root,
            epochs=epochs,
            resume_path=resume,
            batch_size=args.batch_size,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_frac=args.warmup_frac,
            metrics_csv_path=metrics_out,
        )
    elif args.overfit_shard is not None:
        shard_path = args.overfit_shard if args.overfit_shard.is_absolute() else (project_root / args.overfit_shard)
        metrics = run_overfit_sanity(
            shard_path=shard_path,
            config=config,
            epochs=int(args.epochs if args.epochs is not None else 30),
            batch_size=int(args.batch_size if args.batch_size is not None else 64),
            lr=float(args.lr if args.lr is not None else 3e-4),
        )
        if metrics["val_main_acc_non_neutral"] <= 0.85 or metrics["val_button_macro_f1"] <= 0.85:
            raise SystemExit(f"Overfit gate failed: {metrics}")
        print("Overfit gate PASSED!")
    else:
        raise SystemExit("Specify either --full-train or --overfit-shard <path>.")


if __name__ == "__main__":
    main()
