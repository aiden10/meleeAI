"""Training, stateful BPTT full-shard cosine training, validation metrics, checkpointing, and overfit sanity check."""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.constants import (
    BITMASK_TO_COMBO_IDX,
    BUTTON_NAMES,
    CHARACTER_INFO,
    INPUT_NOISE_CONT_INDICES,
    load_stick_clusters,
)
from src.dataset import MeleeSequenceStore, StatefulSequenceLoader, create_dataloader, iter_sequence_batches
from src.manifest import load_config, resolve_project_paths
from src.model import GRUTrunk, MeleeBCModel, build_model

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


def _buttons_to_combo_idx(tgt_btn: torch.Tensor) -> torch.Tensor:
    """Convert (..., 5) binary button tensor [A,B,Jump,Z,Shield] to categorical combo indices [0..10]."""
    b = (tgt_btn >= 0.5).to(dtype=torch.long)
    bits = b[..., 0] + 2 * b[..., 1] + 4 * b[..., 2] + 8 * b[..., 3] + 16 * b[..., 4]
    lut = torch.as_tensor(BITMASK_TO_COMBO_IDX, dtype=torch.long, device=tgt_btn.device)
    return lut[bits]


def compute_loss(
    outputs: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    loss_weights: Dict[str, float],
    loss_mask: Optional[torch.Tensor] = None,
    categorical_buttons: bool = False,
    frame_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    main_logits = outputs["main_logits"].reshape(-1, outputs["main_logits"].shape[-1])
    cstick_logits = outputs["cstick_logits"].reshape(-1, outputs["cstick_logits"].shape[-1])
    btn_logits = outputs["button_logits"].reshape(-1, outputs["button_logits"].shape[-1])

    tgt_main = targets["main"].reshape(-1)
    tgt_cstick = targets["cstick"].reshape(-1)
    tgt_btn = targets["buttons"].reshape(-1, len(BUTTON_NAMES))
    fw_flat = frame_weights.reshape(-1) if frame_weights is not None else None

    if loss_mask is not None:
        mask_flat = loss_mask.reshape(-1).to(dtype=torch.bool)
        if not bool(mask_flat.any().item()):
            zero = main_logits.sum() * 0.0
            return zero, zero, zero, zero
        main_logits = main_logits[mask_flat]
        cstick_logits = cstick_logits[mask_flat]
        btn_logits = btn_logits[mask_flat]
        tgt_main = tgt_main[mask_flat]
        tgt_cstick = tgt_cstick[mask_flat]
        tgt_btn = tgt_btn[mask_flat]
        if fw_flat is not None:
            fw_flat = fw_flat[mask_flat]

    if fw_flat is None:
        loss_main = F.cross_entropy(main_logits, tgt_main)
        loss_cstick = F.cross_entropy(cstick_logits, tgt_cstick)
        if categorical_buttons:
            loss_buttons = F.cross_entropy(btn_logits, _buttons_to_combo_idx(tgt_btn))
        else:
            loss_buttons = F.binary_cross_entropy_with_logits(btn_logits, tgt_btn)
    else:
        w = fw_flat.to(dtype=main_logits.dtype)
        w_sum = w.sum().clamp_min(1e-6)
        loss_main = (F.cross_entropy(main_logits, tgt_main, reduction="none") * w).sum() / w_sum
        loss_cstick = (F.cross_entropy(cstick_logits, tgt_cstick, reduction="none") * w).sum() / w_sum
        if categorical_buttons:
            loss_buttons = (
                F.cross_entropy(btn_logits, _buttons_to_combo_idx(tgt_btn), reduction="none") * w
            ).sum() / w_sum
        else:
            btn_per_frame = F.binary_cross_entropy_with_logits(btn_logits, tgt_btn, reduction="none").mean(dim=-1)
            loss_buttons = (btn_per_frame * w).sum() / w_sum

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


def _forward_model(
    model: MeleeBCModel,
    w: Dict[str, torch.Tensor],
    target_buttons: Optional[torch.Tensor] = None,
    hx: Optional[torch.Tensor] = None,
    return_hidden: bool = False,
    return_seq: bool = False,
):
    return model(
        w["cont"],
        w["self_action"],
        w["opp_action"],
        w["stage_idx"],
        opp_char=w.get("opp_char"),
        self_char=w.get("self_char"),
        prev_main=w.get("prev_main"),
        prev_cstick=w.get("prev_cstick"),
        prev_buttons=w.get("prev_buttons"),
        target_buttons=target_buttons,
        hx=hx,
        return_hidden=return_hidden,
        return_seq=return_seq,
    )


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
            outputs = _forward_model(model, w, target_buttons=t["buttons"], return_seq=return_seq)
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


def train_stateful_epoch(
    model: MeleeBCModel,
    optimizer: torch.optim.Optimizer,
    loader: StatefulSequenceLoader,
    device: torch.device,
    config: Dict[str, Any],
    scaler: Optional[torch.amp.GradScaler] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    log_every: int = 250,
) -> Dict[str, float]:
    """Train one full epoch using Stateful Truncated BPTT across concurrent replay slots."""
    assert isinstance(model.trunk, GRUTrunk), "Stateful BPTT requires GRUTrunk."
    model.train()
    tcfg = config["train"]
    loss_weights = tcfg["loss_weights"]
    grad_clip = float(tcfg["grad_clip_norm"])
    cat_buttons = bool(getattr(model.head, "categorical_buttons", False))
    offstage_w = float(tcfg.get("offstage_loss_weight", 1.0))
    onset_w = float(tcfg.get("button_onset_weight", 1.0))
    noise_std = float(tcfg.get("input_noise_std", 0.0))
    noise_idx = [i for i in INPUT_NOISE_CONT_INDICES if i < int(model.encoder.cont_dim)]

    hx: Optional[torch.Tensor] = None
    total_samples = 0
    sum_total = 0.0
    sum_main = 0.0
    sum_cstick = 0.0
    sum_buttons = 0.0

    t0 = time.monotonic()
    for step_idx, (window, targets, reset_mask, loss_mask) in enumerate(loader, start=1):
        w, t = _move_batch(window, targets, device)
        r_mask = reset_mask.to(device=device)
        l_mask = loss_mask.to(device=device)
        valid_frames = int(l_mask.sum().item())

        # Compute per-frame importance weights BEFORE adding input noise
        frame_weights: Optional[torch.Tensor] = None
        if offstage_w > 1.0 or onset_w > 1.0:
            fw = torch.ones_like(l_mask, dtype=torch.float32)
            if offstage_w > 1.0:
                offstage = w["cont"][..., 13] > 0.5
                fw = torch.where(offstage, fw * offstage_w, fw)
            if onset_w > 1.0 and "prev_buttons" in w:
                onset = ((t["buttons"] > 0.5) & (w["prev_buttons"] < 0.5)).any(dim=-1)
                fw = torch.where(onset, fw * onset_w, fw)
            frame_weights = fw.clamp_max(6.0)

        # Anti-SD Gaussian perturbation on continuous positions and velocities
        if noise_std > 0.0:
            cont_noisy = w["cont"].clone()
            cont_noisy[..., noise_idx] = cont_noisy[..., noise_idx] + (
                torch.randn_like(cont_noisy[..., noise_idx]) * noise_std
            )
            w["cont"] = cont_noisy

        bsz = int(w["cont"].shape[0])
        if hx is None or hx.shape[1] != bsz:
            hx = model.trunk.init_hidden(bsz, device=device)
        else:
            hx = hx.detach()
            if bool(r_mask.any().item()):
                hx = hx.clone()
                hx[:, r_mask, :] = 0.0

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device):
            outputs, h_next = _forward_model(
                model,
                w,
                target_buttons=t["buttons"],
                hx=hx,
                return_hidden=True,
                return_seq=True,
            )
            loss, l_main, l_cstick, l_btn = compute_loss(
                outputs,
                t,
                loss_weights,
                loss_mask=l_mask,
                categorical_buttons=cat_buttons,
                frame_weights=frame_weights,
            )

        hx = h_next.detach()
        if valid_frames == 0:
            if scheduler is not None:
                scheduler.step()
            continue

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

        total_samples += valid_frames
        sum_total += float(loss.item()) * valid_frames
        sum_main += float(l_main.item()) * valid_frames
        sum_cstick += float(l_cstick.item()) * valid_frames
        sum_buttons += float(l_btn.item()) * valid_frames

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


@torch.no_grad()
def evaluate_stateful_gru(
    model: MeleeBCModel,
    loader: StatefulSequenceLoader,
    device: torch.device,
    config: Dict[str, Any],
) -> Dict[str, float]:
    """Evaluate stateful GRU honestly using predicted buttons (no teacher forcing) with carried hx."""
    assert isinstance(model.trunk, GRUTrunk), "Stateful eval requires GRUTrunk."
    model.eval()
    loss_weights = config["train"]["loss_weights"]
    cat_buttons = bool(getattr(model.head, "categorical_buttons", False))

    hx: Optional[torch.Tensor] = None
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

    for window, targets, reset_mask, loss_mask in loader:
        w, t = _move_batch(window, targets, device)
        r_mask = reset_mask.to(device=device)
        l_mask = loss_mask.to(device=device)

        bsz = int(w["cont"].shape[0])
        if hx is None or hx.shape[1] != bsz:
            hx = model.trunk.init_hidden(bsz, device=device)
        else:
            if bool(r_mask.any().item()):
                hx = hx.clone()
                hx[:, r_mask, :] = 0.0

        with _autocast_ctx(device):
            # Honest validation: target_buttons=None so stick heads condition on predicted buttons
            outputs, h_next = _forward_model(
                model,
                w,
                target_buttons=None,
                hx=hx,
                return_hidden=True,
                return_seq=True,
            )
            loss, l_main, l_cstick, l_btn = compute_loss(
                outputs, t, loss_weights, loss_mask=l_mask, categorical_buttons=cat_buttons
            )

        hx = h_next.detach()
        mask_flat = l_mask.reshape(-1)
        valid_frames = int(mask_flat.sum().item())
        if valid_frames == 0:
            continue

        total_samples += valid_frames
        sum_total += float(loss.item()) * valid_frames
        sum_main += float(l_main.item()) * valid_frames
        sum_cstick += float(l_cstick.item()) * valid_frames
        sum_buttons += float(l_btn.item()) * valid_frames

        pred_main = outputs["main_logits"].reshape(-1, outputs["main_logits"].shape[-1])[mask_flat].argmax(dim=-1)
        tgt_main = t["main"].reshape(-1)[mask_flat]
        main_correct_all += int((pred_main == tgt_main).sum().item())

        non_neutral_mask = tgt_main != 0
        nn_count = int(non_neutral_mask.sum().item())
        if nn_count > 0:
            main_total_non_neutral += nn_count
            main_correct_non_neutral += int((pred_main[non_neutral_mask] == tgt_main[non_neutral_mask]).sum().item())

        btn_logits_flat = outputs["button_logits"].reshape(-1, outputs["button_logits"].shape[-1])[mask_flat]
        tgt_btn_flat = t["buttons"].reshape(-1, n_btns)[mask_flat]
        if cat_buttons:
            pred_combo = btn_logits_flat.argmax(dim=-1)
            pred_btn = (model.head.combo_table[pred_combo] >= 0.5).cpu()
        else:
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
            outputs = _forward_model(model, w, target_buttons=None, return_seq=return_seq)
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
    strict: bool = True,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if strict:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        src_sd = ckpt["model_state_dict"]
        dst_sd = model.state_dict()
        matched = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
        incompatible = model.load_state_dict(matched, strict=False)
        print(
            f"Partial checkpoint load: matched={len(matched)}/{len(dst_sd)}, "
            f"freshly_init={list(incompatible.missing_keys)}"
        )
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


def _attach_stick_clusters_to_config(config: Dict[str, Any], project_root: Path) -> Tuple[np.ndarray, np.ndarray]:
    paths = resolve_project_paths(config, project_root)
    cluster_path = paths["state_dir"] / "stick_clusters.json"
    centroids, mirror_map = load_stick_clusters(cluster_path if cluster_path.is_file() else None)
    if config["model"].get("num_main_classes") is None or int(config["model"].get("num_main_classes", 17)) == len(centroids):
        config["model"]["num_main_classes"] = int(len(centroids))
        config["model"]["stick_centroids"] = centroids.tolist()
        config["model"]["stick_mirror_map"] = mirror_map.tolist()
    return centroids, mirror_map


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
    train_shards_dir: Optional[Path] = None,
    best_out_path: Optional[Path] = None,
    latest_out_path: Optional[Path] = None,
    reset_best_val: bool = False,
    max_shards_in_ram: int = 35,
) -> Dict[str, float]:
    """Train across ALL accumulated train shards for full epochs with linear warmup + cosine LR decay."""
    paths = resolve_project_paths(config, project_root)
    tr_dir = train_shards_dir if train_shards_dir is not None else paths["train_shards_dir"]
    train_shard_paths = sorted(tr_dir.glob("*.pt"))
    val_shard_paths = sorted(paths["val_shards_dir"].glob("val_*.pt"))
    if not train_shard_paths or not val_shard_paths:
        raise RuntimeError(f"Full train requires both train ({tr_dir}) and val shards to be present.")

    _, mirror_map = _attach_stick_clusters_to_config(config, project_root)
    default_self_char = int(CHARACTER_INFO[config["target_character"].upper()]["internal_id"])  # type: ignore[arg-type]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    best_val_loss = float("inf")

    if resume_path is not None and resume_path.exists():
        strict_load = not bool(config["model"].get("categorical_buttons", False))
        ckpt = load_checkpoint(resume_path, model, optimizer=None, map_location=device, strict=strict_load)
        prev_val = ckpt.get("val_metrics", {}).get("val_loss_total")
        if prev_val is not None and not reset_best_val:
            best_val_loss = float(prev_val)
        print(f"Loaded weights from {resume_path} (starting best_val_loss={best_val_loss:.4f})")

    tcfg = config["train"]
    mcfg = config["model"]
    base_lr = float(lr if lr is not None else tcfg["lr"])
    target_min_lr = float(min_lr if min_lr is not None else tcfg.get("min_lr", 3e-5))
    w_frac = float(warmup_frac if warmup_frac is not None else tcfg.get("warmup_frac", 0.05))
    bsz = int(batch_size if batch_size is not None else tcfg.get("full_train_batch_size", 128))
    seq_len = int(mcfg.get("seq_len", 64))
    stateful_bptt = bool(mcfg.get("stateful_bptt", False))
    burn_in_frames = int(tcfg.get("burn_in_frames", 16))
    mirror_prob = float(tcfg.get("mirror_prob", 0.5)) if stateful_bptt else 0.0
    mask_sd_frames = int(tcfg.get("mask_sd_frames", 0))
    loss_weights = tcfg["loss_weights"]
    grad_clip = float(tcfg["grad_clip_norm"])

    val_store = MeleeSequenceStore(val_shard_paths, seq_len=seq_len, default_self_char=default_self_char)

    # Stream shard groups if dataset exceeds max_shards_in_ram to avoid peak RAM spikes on 16GB hosts
    stream_groups = stateful_bptt and (len(train_shard_paths) > int(max_shards_in_ram))
    train_store: Optional[MeleeSequenceStore] = None
    total_train_frames = 0
    total_train_trajs = 0
    if stream_groups:
        total_chunks_est = 0
        for sp in train_shard_paths:
            sh = torch.load(sp, map_location="cpu", weights_only=True)
            total_train_frames += int(sh["cont"].shape[0])
            st = sh["replay_starts"].tolist()
            total_train_trajs += max(0, len(st) - 1)
            for i in range(len(st) - 1):
                total_chunks_est += (st[i + 1] - st[i] + seq_len - 1) // seq_len
            del sh
        gc.collect()
        steps_per_epoch = max(1, (total_chunks_est + bsz - 1) // bsz)
    else:
        train_store = MeleeSequenceStore(train_shard_paths, seq_len=seq_len, default_self_char=default_self_char)
        total_train_frames = train_store.total_frames
        total_train_trajs = len(train_store.replay_ranges)
        if stateful_bptt:
            probe_loader = StatefulSequenceLoader(
                train_store,
                batch_size=bsz,
                seq_len=seq_len,
                burn_in_frames=burn_in_frames,
                shuffle_replays=True,
                mirror_prob=mirror_prob,
                main_mirror_map=mirror_map,
            )
            steps_per_epoch = probe_loader.estimate_steps()
        else:
            steps_per_epoch = math.ceil(int(train_store.non_overlapping_starts.shape[0]) / bsz)

    val_stateful_loader = (
        StatefulSequenceLoader(
            val_store,
            batch_size=bsz,
            seq_len=seq_len,
            burn_in_frames=burn_in_frames,
            shuffle_replays=False,
            mirror_prob=0.0,
            main_mirror_map=mirror_map,
        )
        if stateful_bptt
        else None
    )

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

    best_ckpt = best_out_path if best_out_path is not None else (paths["checkpoints_dir"] / "best.pt")
    latest_ckpt = latest_out_path if latest_out_path is not None else (paths["checkpoints_dir"] / "latest.pt")

    print(
        f"Full-train starting (stateful_bptt={stateful_bptt}, stream_groups={stream_groups}, "
        f"mirror_prob={mirror_prob}, cat_btn={bool(mcfg.get('categorical_buttons', False))}, "
        f"offstage_w={tcfg.get('offstage_loss_weight', 1.0)}, onset_w={tcfg.get('button_onset_weight', 1.0)}, "
        f"noise={tcfg.get('input_noise_std', 0.0)}, mask_sd={mask_sd_frames}): "
        f"shards={len(train_shard_paths)} ({total_train_frames:,} frames, {total_train_trajs} trajs), "
        f"val={val_store.total_frames:,} frames, epochs={epochs}, bsz={bsz}, seq_len={seq_len}, "
        f"steps/epoch~{steps_per_epoch}, lr={base_lr:.1e}->{target_min_lr:.1e}"
    )

    last_val: Dict[str, float] = {}
    for epoch in range(1, int(epochs) + 1):
        ep_t0 = time.monotonic()
        if stateful_bptt and stream_groups:
            rng_ep = random.Random(int(config.get("seed", 42)) + epoch * 101)
            shuffled_shards = list(train_shard_paths)
            rng_ep.shuffle(shuffled_shards)
            g_size = int(max_shards_in_ram)
            n_groups = (len(shuffled_shards) + g_size - 1) // g_size
            acc_frames = 0
            acc_total = 0.0
            acc_main = 0.0
            acc_cstick = 0.0
            acc_btn = 0.0
            for g_idx, gs in enumerate(range(0, len(shuffled_shards), g_size)):
                g_paths = shuffled_shards[gs : gs + g_size]
                g_store = MeleeSequenceStore(g_paths, seq_len=seq_len, default_self_char=default_self_char)
                g_loader = StatefulSequenceLoader(
                    g_store,
                    batch_size=bsz,
                    seq_len=seq_len,
                    burn_in_frames=burn_in_frames,
                    shuffle_replays=True,
                    mirror_prob=mirror_prob,
                    main_mirror_map=mirror_map,
                    mask_sd_frames=mask_sd_frames,
                    seed=int(config.get("seed", 42)) + epoch * 1000 + g_idx,
                )
                g_tr = train_stateful_epoch(
                    model=model,
                    optimizer=optimizer,
                    loader=g_loader,
                    device=device,
                    config=config,
                    scaler=scaler,
                    scheduler=scheduler,
                    log_every=250,
                )
                w_f = g_store.total_frames
                acc_frames += w_f
                acc_total += g_tr["train_loss_total"] * w_f
                acc_main += g_tr["train_loss_main"] * w_f
                acc_cstick += g_tr["train_loss_cstick"] * w_f
                acc_btn += g_tr["train_loss_buttons"] * w_f
                print(
                    f"  [Epoch {epoch}/{epochs} group {g_idx + 1}/{n_groups}] "
                    f"group_loss={g_tr['train_loss_total']:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}"
                )
                del g_loader, g_store
                gc.collect()
            denom = max(acc_frames, 1)
            tr = {
                "train_loss_total": acc_total / denom,
                "train_loss_main": acc_main / denom,
                "train_loss_cstick": acc_cstick / denom,
                "train_loss_buttons": acc_btn / denom,
            }
            assert val_stateful_loader is not None
            ev = evaluate_stateful_gru(model, val_stateful_loader, device, config)
        elif stateful_bptt:
            assert train_store is not None
            tr_loader = StatefulSequenceLoader(
                train_store,
                batch_size=bsz,
                seq_len=seq_len,
                burn_in_frames=burn_in_frames,
                shuffle_replays=True,
                mirror_prob=mirror_prob,
                main_mirror_map=mirror_map,
                mask_sd_frames=mask_sd_frames,
                seed=int(config.get("seed", 42)) + epoch,
            )
            tr = train_stateful_epoch(
                model=model,
                optimizer=optimizer,
                loader=tr_loader,
                device=device,
                config=config,
                scaler=scaler,
                scheduler=scheduler,
                log_every=250,
            )
            assert val_stateful_loader is not None
            ev = evaluate_stateful_gru(model, val_stateful_loader, device, config)
        else:
            assert train_store is not None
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
    project_root: Path,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> Dict[str, float]:
    _, mirror_map = _attach_stick_clusters_to_config(config, project_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(config["train"]["weight_decay"]),
    )
    trunk_type = str(config["model"].get("trunk", "mlp")).lower()
    stateful_bptt = bool(config["model"].get("stateful_bptt", False))

    default_self_char = int(CHARACTER_INFO[config["target_character"].upper()]["internal_id"])  # type: ignore[arg-type]
    last_metrics: Dict[str, float] = {}
    if trunk_type == "gru" and stateful_bptt:
        overfit_cfg = {**config, "train": {**config["train"], "input_noise_std": 0.0, "mask_sd_frames": 0}}
        seq_len = int(config["model"].get("seq_len", 128))
        burn_in = int(config["train"].get("burn_in_frames", 16))
        store = MeleeSequenceStore([shard_path], seq_len=seq_len, default_self_char=default_self_char)
        # Use 2 slots for a single replay so span-dropout variance stays low without wasting 8x CPU time
        if len(store.replay_ranges) == 1:
            store.replay_ranges = store.replay_ranges * 2
        eval_store = MeleeSequenceStore([shard_path], seq_len=seq_len, default_self_char=default_self_char)
        eval_loader = StatefulSequenceLoader(
            eval_store,
            batch_size=1,
            seq_len=seq_len,
            burn_in_frames=burn_in,
            shuffle_replays=False,
            mirror_prob=0.0,
            main_mirror_map=mirror_map,
        )
        for epoch in range(1, epochs + 1):
            tr_loader = StatefulSequenceLoader(
                store,
                batch_size=min(2, len(store.replay_ranges)),
                seq_len=seq_len,
                burn_in_frames=burn_in,
                shuffle_replays=False,
                mirror_prob=0.0,
                main_mirror_map=mirror_map,
            )
            tr = train_stateful_epoch(model, optimizer, tr_loader, device, overfit_cfg, log_every=0)
            if epoch in (1, 5, 10, 20, 30, 40, epochs):
                ev = evaluate_stateful_gru(model, eval_loader, device, overfit_cfg)
                last_metrics = {**tr, **ev}
                print(
                    f"[Stateful GRU] Epoch {epoch:2d}/{epochs} | "
                    f"train_loss={tr['train_loss_total']:.4f} | "
                    f"eval_loss={ev['val_loss_total']:.4f} | "
                    f"main_acc_nn={ev['val_main_acc_non_neutral']:.4f} | "
                    f"btn_macro_f1={ev['val_button_macro_f1']:.4f}"
                )
        return last_metrics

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
    parser.add_argument("--train-shards-dir", type=Path, default=None)
    parser.add_argument("--best-out", type=Path, default=None)
    parser.add_argument("--latest-out", type=Path, default=None)
    parser.add_argument("--reset-best-val", action="store_true")
    parser.add_argument("--max-shards-in-ram", type=int, default=35)
    parser.add_argument("--categorical-buttons", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--offstage-weight", type=float, default=None)
    parser.add_argument("--onset-weight", type=float, default=None)
    parser.add_argument("--input-noise", type=float, default=None)
    parser.add_argument("--mask-sd-frames", type=int, default=None)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    project_root = config_path.parent
    if args.categorical_buttons is not None:
        config["model"]["categorical_buttons"] = bool(args.categorical_buttons)
    if args.offstage_weight is not None:
        config["train"]["offstage_loss_weight"] = float(args.offstage_weight)
    if args.onset_weight is not None:
        config["train"]["button_onset_weight"] = float(args.onset_weight)
    if args.input_noise is not None:
        config["train"]["input_noise_std"] = float(args.input_noise)
    if args.mask_sd_frames is not None:
        config["train"]["mask_sd_frames"] = int(args.mask_sd_frames)

    def _res(p: Optional[Path]) -> Optional[Path]:
        if p is None:
            return None
        return p if p.is_absolute() else (project_root / p)

    if args.full_train:
        epochs = int(args.epochs if args.epochs is not None else config["train"].get("full_train_epochs", 6))
        run_full_train(
            config=config,
            project_root=project_root,
            epochs=epochs,
            resume_path=_res(args.resume),
            batch_size=args.batch_size,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_frac=args.warmup_frac,
            metrics_csv_path=_res(args.metrics_out),
            train_shards_dir=_res(args.train_shards_dir),
            best_out_path=_res(args.best_out),
            latest_out_path=_res(args.latest_out),
            reset_best_val=bool(args.reset_best_val),
            max_shards_in_ram=int(args.max_shards_in_ram),
        )
    elif args.overfit_shard is not None:
        shard_path = args.overfit_shard if args.overfit_shard.is_absolute() else (project_root / args.overfit_shard)
        metrics = run_overfit_sanity(
            shard_path=shard_path,
            config=config,
            project_root=project_root,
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
