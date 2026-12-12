"""Incremental BC pipeline: manifest -> val ingestion -> batch ingest/train/eval -> checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.dataset import create_dataloader
from src.ingest import ingest_batch
from src.manifest import atomic_write_json, build_manifest, load_config, resolve_project_paths
from src.model import build_model
from src.train import evaluate, load_checkpoint, save_checkpoint, train_epochs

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


def run_pipeline(config_path: Path, max_batches: int | None = None) -> None:
    config = load_config(config_path)
    project_root = config_path.parent
    paths = resolve_project_paths(config, project_root)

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

    context_frames = int(config["model"]["context_frames"])
    train_bsz = int(config["train"]["batch_size"])
    epochs_per_batch = int(config["train"]["epochs_per_batch"])
    num_workers = int(config["train"]["num_workers"])
    pin_mem = device.type == "cuda"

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

        train_shard_paths = sorted(paths["train_shards_dir"].glob("batch_*.pt"))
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
        val_metrics = evaluate(model=model, loader=val_loader, device=device, config=config)

        next_train_idx = t_start + len(batch_files)
        row = {
            "batch_id": batch_id,
            "next_train_idx": next_train_idx,
            "train_frames": train_frames,
            "val_frames": val_frames,
            **train_metrics,
            **val_metrics,
        }
        _append_metrics_row(metrics_csv, row)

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
        atomic_write_json(progress_path, progress)

        print(
            f"[Batch {batch_id:04d}] train_frames={train_frames} | "
            f"train_loss={train_metrics['train_loss_total']:.4f} | "
            f"val_loss={val_metrics['val_loss_total']:.4f} | "
            f"val_main_acc_nn={val_metrics['val_main_acc_non_neutral']:.4f} | "
            f"val_btn_f1={val_metrics['val_button_macro_f1']:.4f} | "
            f"best_val={progress['best_val_loss']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run incremental Melee BC training pipeline.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config.yaml")
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()
    run_pipeline(args.config.resolve(), max_batches=args.max_batches)


if __name__ == "__main__":
    main()
