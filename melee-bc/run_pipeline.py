"""Incremental BC pipeline: manifest -> val ingestion -> batch ingest/train/eval/CPU match -> checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src.dataset import MeleeSequenceStore, create_dataloader
from src.eval_live import evaluate_vs_cpu
from src.ingest import ingest_batch
from src.manifest import atomic_write_json, build_manifest, load_config, resolve_project_paths
from src.model import build_model
from src.train import (
    _attach_stick_clusters_to_config,
    evaluate,
    evaluate_gru,
    load_checkpoint,
    save_checkpoint,
    train_epochs,
    train_gru_steps,
)

METRICS_HEADER = [
    "batch_id",
    "next_train_idx",
    "train_frames",
    "val_frames",
    "train_loss_total",
    "val_loss_total",
    "val_loss_main",
    "val_loss_cstick",
    "val_loss_buttons",
    "val_main_acc_all",
    "val_main_acc_non_neutral",
    "val_button_macro_f1",
    "cpu_stocks_taken",
    "cpu_stocks_lost",
    "cpu_match_won",
    "cpu_match_frames",
    "cpu_eval_status",
]


def _load_or_init_progress(progress_path: Path) -> Dict[str, Any]:
    if progress_path.exists():
        with open(progress_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "val_ingested": False,
        "val_next_idx": 0,
        "val_shards_count": 0,
        "next_train_idx": 0,
        "completed_batches": 0,
        "best_val_loss": float("inf"),
    }


def _append_metrics_row(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in METRICS_HEADER})


def _git_commit_progress(project_root: Path, message: str) -> None:
    repo_root = project_root.parent
    try:
        subprocess.run(
            ["git", "add", "melee-bc/state/metrics.csv", "melee-bc/state/progress.json"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        diff = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=str(repo_root),
            capture_output=True,
        )
        if diff.returncode == 0:
            return
        subprocess.run(
            ["git", "commit", "-m", message],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        print(f"Git committed: {message}")
    except Exception as exc:
        print(f"Warning: git commit failed ({exc})")


def run_pipeline(
    config_path: Path,
    max_batches: Optional[int] = None,
    commit_every: Optional[int] = None,
) -> None:
    config = load_config(config_path)
    project_root = config_path.parent
    paths = resolve_project_paths(config, project_root)
    _attach_stick_clusters_to_config(config, project_root)

    for key in ("state_dir", "tmp_raw_dir", "train_shards_dir", "val_shards_dir", "checkpoints_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)

    manifest_path = paths["state_dir"] / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = build_manifest(config, project_root)

    progress_path = paths["state_dir"] / "progress.json"
    progress = _load_or_init_progress(progress_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    use_fp16_scaler = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if device.type == "cuda" else None

    latest_ckpt = paths["checkpoints_dir"] / "latest.pt"
    best_ckpt = paths["checkpoints_dir"] / "best.pt"
    if latest_ckpt.exists():
        load_checkpoint(latest_ckpt, model, optimizer, map_location=device)
        print(
            f"Resumed from {latest_ckpt.name}: completed_batches={progress['completed_batches']}, "
            f"next_train_idx={progress['next_train_idx']}, best_val_loss={progress['best_val_loss']:.4f}"
        )

    # Phase 1: Ingest locked validation split in chunks
    val_files: List[str] = manifest["val_files"]
    val_chunk_size = int(config["ingest"]["val_chunk_size"])
    while not progress["val_ingested"]:
        v_start = int(progress["val_next_idx"])
        if v_start >= len(val_files):
            progress["val_ingested"] = True
            atomic_write_json(progress_path, progress)
            break

        chunk = val_files[v_start : v_start + val_chunk_size]
        val_shard_idx = int(progress["val_shards_count"])
        val_shard_path = paths["val_shards_dir"] / f"val_{val_shard_idx:04d}.pt"
        stats = ingest_batch(chunk, val_shard_path, config, project_root)
        print(f"Val chunk {val_shard_idx:04d} ({v_start}..{v_start + len(chunk)}/{len(val_files)}): {stats}")

        if stats["shard_written"]:
            progress["val_shards_count"] = val_shard_idx + 1
        progress["val_next_idx"] = v_start + len(chunk)
        if progress["val_next_idx"] >= len(val_files):
            progress["val_ingested"] = True
        atomic_write_json(progress_path, progress)

    val_shard_paths = sorted(paths["val_shards_dir"].glob("val_*.pt"))
    if not val_shard_paths:
        raise RuntimeError("No validation shards available after validation ingestion.")

    trunk_type = str(config["model"].get("trunk", "mlp")).lower()
    context_frames = int(config["model"]["context_frames"])
    seq_len = int(config["model"].get("seq_len", 64))
    train_bsz = int(config["train"]["batch_size"])
    epochs_per_batch = int(config["train"]["epochs_per_batch"])
    num_workers = int(config["train"]["num_workers"])
    pin_mem = device.type == "cuda"

    val_store: Optional[MeleeSequenceStore] = None
    val_loader = None
    if trunk_type == "gru":
        val_store = MeleeSequenceStore(val_shard_paths, seq_len=seq_len)
        val_frames = val_store.non_overlapping_frames
    else:
        val_loader = create_dataloader(
            val_shard_paths,
            context_frames=context_frames,
            batch_size=train_bsz,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
        )
        val_frames = len(val_loader.dataset)  # type: ignore[arg-type]

    # Phase 2: Incremental train batch loop
    train_files: List[str] = manifest["train_files"]
    ingest_bsz = int(config["ingest"]["batch_size"])
    metrics_csv = paths["state_dir"] / "metrics.csv"
    eval_live_cfg = config.get("eval_live", {})
    eval_live_enabled = bool(eval_live_cfg.get("enabled", False))
    eval_every = max(1, int(eval_live_cfg.get("eval_every_n_batches", 1)))
    uncommitted_batches = 0
    last_batch_id: Optional[int] = None

    while int(progress["next_train_idx"]) < len(train_files):
        batch_id = int(progress["completed_batches"])
        if max_batches is not None and batch_id >= max_batches:
            print(f"Reached max_batches={max_batches} (completed_batches={batch_id}). Stopping.")
            break

        t_start = int(progress["next_train_idx"])
        batch_files = train_files[t_start : t_start + ingest_bsz]
        train_shard_path = paths["train_shards_dir"] / f"batch_{batch_id:04d}.pt"

        if not train_shard_path.exists():
            stats = ingest_batch(batch_files, train_shard_path, config, project_root)
            print(f"Train batch {batch_id:04d} ingest: {stats}")
            if not stats["shard_written"]:
                progress["next_train_idx"] = t_start + len(batch_files)
                atomic_write_json(progress_path, progress)
                continue

        # Select ONLY shards up to batch_id so reused shards remain strictly incremental
        train_shard_paths = [
            paths["train_shards_dir"] / f"batch_{i:04d}.pt"
            for i in range(batch_id + 1)
            if (paths["train_shards_dir"] / f"batch_{i:04d}.pt").exists()
        ]

        if trunk_type == "gru":
            train_store = MeleeSequenceStore(train_shard_paths, seq_len=seq_len)
            train_frames = train_store.total_frames
            train_metrics = train_gru_steps(
                model=model,
                optimizer=optimizer,
                store=train_store,
                device=device,
                config=config,
                scaler=scaler,
            )
            assert val_store is not None
            val_metrics = evaluate_gru(model=model, store=val_store, device=device, config=config)
            del train_store
        else:
            train_loader = create_dataloader(
                train_shard_paths,
                context_frames=context_frames,
                batch_size=train_bsz,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_mem,
            )
            train_frames = len(train_loader.dataset)  # type: ignore[arg-type]
            train_metrics = train_epochs(
                model=model,
                optimizer=optimizer,
                loader=train_loader,
                device=device,
                epochs=epochs_per_batch,
                config=config,
                scaler=scaler,
            )
            assert val_loader is not None
            val_metrics = evaluate(model=model, loader=val_loader, device=device, config=config)
            del train_loader

        next_train_idx = t_start + len(batch_files)

        best_val = float(progress.get("best_val_loss", float("inf")))
        if math.isnan(best_val) or val_metrics["val_loss_total"] < best_val:
            progress["best_val_loss"] = float(val_metrics["val_loss_total"])
            save_checkpoint(
                best_ckpt,
                model=model,
                optimizer=None,
                config=config,
                extra={"batch_id": batch_id, "val_metrics": val_metrics},
            )

        progress["completed_batches"] = batch_id + 1
        progress["next_train_idx"] = next_train_idx

        save_checkpoint(
            latest_ckpt,
            model=model,
            optimizer=optimizer,
            config=config,
            extra={"batch_id": batch_id, "progress": progress},
        )

        is_last_batch = (next_train_idx >= len(train_files)) or (
            max_batches is not None and (batch_id + 1) >= max_batches
        )
        should_eval_cpu = eval_live_enabled and ((batch_id % eval_every == 0) or is_last_batch)

        if should_eval_cpu:
            cpu_metrics = evaluate_vs_cpu(
                checkpoint_path=latest_ckpt,
                iso_path=str(eval_live_cfg["iso_path"]),
                dolphin_path=str(eval_live_cfg["dolphin_path"]),
                port=int(eval_live_cfg.get("port", 1)),
                opponent_port=int(eval_live_cfg.get("opponent_port", 2)),
                cpu_level=int(eval_live_cfg.get("cpu_level", 3)),
                opponent_char=str(eval_live_cfg.get("opponent_char", "MARTH")),
                stage=str(eval_live_cfg.get("stage", "BATTLEFIELD")),
                sample=bool(eval_live_cfg.get("sample", True)),
                sample_cstick=bool(eval_live_cfg.get("sample_cstick", True)),
                sample_buttons=eval_live_cfg.get("sample_buttons", None),
                temperature=float(eval_live_cfg.get("temperature", 0.9)),
                button_threshold=float(eval_live_cfg.get("button_threshold", 0.50)),
                shield_threshold=float(eval_live_cfg.get("shield_threshold", 0.65)),
                gru_window_mode=eval_live_cfg.get("gru_window_mode", None),
                max_match_frames=int(eval_live_cfg.get("max_match_frames", 29400)),
                menu_timeout_sec=float(eval_live_cfg.get("menu_timeout_sec", 120.0)),
                gfx_backend=str(eval_live_cfg.get("gfx_backend", "Null")),
                emulation_speed=float(eval_live_cfg.get("emulation_speed", 0.0)),
                blocking_input=bool(eval_live_cfg.get("blocking_input", False)),
                use_exi_inputs=bool(eval_live_cfg.get("use_exi_inputs", True)),
                enable_ffw=bool(eval_live_cfg.get("enable_ffw", True)),
                backend=str(eval_live_cfg.get("backend", "wsl_exiai")),
                wsl_distro=str(eval_live_cfg.get("wsl_distro", "Ubuntu")),
                wsl_python=str(eval_live_cfg.get("wsl_python", "~/melee-bc-venv/bin/python")),
                wsl_dolphin_path=str(
                    eval_live_cfg.get("wsl_dolphin_path", "~/slippi-exiai/squashfs-root/AppRun")
                ),
            )
        else:
            cpu_metrics = {
                "cpu_stocks_taken": "",
                "cpu_stocks_lost": "",
                "cpu_match_won": "",
                "cpu_match_frames": "",
                "cpu_eval_status": "skipped",
            }

        row = {
            "batch_id": batch_id,
            "next_train_idx": next_train_idx,
            "train_frames": train_frames,
            "val_frames": val_frames,
            **train_metrics,
            **val_metrics,
            **cpu_metrics,
        }
        _append_metrics_row(metrics_csv, row)
        atomic_write_json(progress_path, progress)

        speed_tag = (
            f", {cpu_metrics['effective_speed_x']}x" if cpu_metrics.get("effective_speed_x") else ""
        )
        cpu_summary = (
            f"{cpu_metrics['cpu_stocks_taken']}-{cpu_metrics['cpu_stocks_lost']} "
            f"({cpu_metrics['cpu_eval_status']}, {cpu_metrics['cpu_match_frames']}f{speed_tag})"
            if should_eval_cpu
            else "skipped"
        )
        print(
            f"[Batch {batch_id:04d}] train_frames={train_frames} | "
            f"train_loss={train_metrics['train_loss_total']:.4f} | "
            f"val_loss={val_metrics['val_loss_total']:.4f} | "
            f"val_main_acc_nn={val_metrics['val_main_acc_non_neutral']:.4f} | "
            f"val_btn_f1={val_metrics['val_button_macro_f1']:.4f} | "
            f"cpu_stocks={cpu_summary}"
        )

        uncommitted_batches += 1
        last_batch_id = batch_id
        if commit_every is not None and commit_every > 0 and uncommitted_batches >= commit_every:
            _git_commit_progress(project_root, f"Record GRU training metrics through batch {batch_id:04d}")
            uncommitted_batches = 0

    if commit_every is not None and commit_every > 0 and uncommitted_batches > 0 and last_batch_id is not None:
        _git_commit_progress(project_root, f"Record GRU training metrics through batch {last_batch_id:04d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run incremental Melee BC training pipeline.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config.yaml")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--commit-every", type=int, default=None)
    args = parser.parse_args()
    run_pipeline(args.config.resolve(), max_batches=args.max_batches, commit_every=args.commit_every)


if __name__ == "__main__":
    main()
