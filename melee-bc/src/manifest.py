"""Generate and persist deterministic 90/10 train/val replay manifest from Hugging Face."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import yaml
from huggingface_hub import HfApi

from src.constants import CHARACTER_INFO, build_stage_maps


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Write JSON atomically via a temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_paths(config: Dict[str, Any], base_dir: Path) -> Dict[str, Path]:
    paths_cfg = config["paths"]
    return {
        "base_dir": base_dir,
        "state_dir": base_dir / paths_cfg["state_dir"],
        "tmp_raw_dir": base_dir / paths_cfg["tmp_raw_dir"],
        "shards_dir": base_dir / paths_cfg["shards_dir"],
        "train_shards_dir": base_dir / paths_cfg["shards_dir"] / "train",
        "val_shards_dir": base_dir / paths_cfg["shards_dir"] / "val",
        "checkpoints_dir": base_dir / paths_cfg["checkpoints_dir"],
    }


def _should_drop_by_filename(filename: str, non_whitelisted_tags: tuple[str, ...]) -> bool:
    upper_name = filename.upper()
    return any(tag in upper_name for tag in non_whitelisted_tags)


def build_manifest(config: Dict[str, Any], project_root: Path) -> Dict[str, Any]:
    """List HF repo .slp files for target_character, pre-filter stage tags, shuffle, and split 90/10."""
    target_char = config["target_character"].upper()
    if target_char not in CHARACTER_INFO:
        raise ValueError(f"Unsupported target_character: {target_char!r}")

    hf_dir = str(CHARACTER_INFO[target_char]["hf_dir"])
    repo_id = config["hf_repo_id"]
    seed = int(config["seed"])
    val_fraction = float(config["val_fraction"])

    stage_maps = build_stage_maps(config["stages"])
    non_whitelisted_tags: tuple[str, ...] = stage_maps["non_whitelisted_filename_tags"]  # type: ignore[assignment]

    api = HfApi()
    tree_entries = api.list_repo_tree(
        repo_id=repo_id,
        path_in_repo=hf_dir,
        repo_type="dataset",
        recursive=True,
    )

    all_slp: List[str] = []
    for entry in tree_entries:
        entry_path = getattr(entry, "path", None)
        if entry_path and entry_path.lower().endswith(".slp"):
            all_slp.append(entry_path)

    all_slp.sort()
    kept_files: List[str] = []
    prefiltered_dropped = 0
    for rel_path in all_slp:
        if _should_drop_by_filename(Path(rel_path).name, non_whitelisted_tags):
            prefiltered_dropped += 1
        else:
            kept_files.append(rel_path)

    rng = random.Random(seed)
    rng.shuffle(kept_files)

    n_val = int(len(kept_files) * val_fraction)
    val_files = kept_files[:n_val]
    train_files = kept_files[n_val:]

    manifest = {
        "repo_id": repo_id,
        "target_character": target_char,
        "hf_dir": hf_dir,
        "seed": seed,
        "val_fraction": val_fraction,
        "total_listed": len(all_slp),
        "prefiltered_dropped": prefiltered_dropped,
        "total_kept": len(kept_files),
        "val_count": len(val_files),
        "train_count": len(train_files),
        "val_files": val_files,
        "train_files": train_files,
        "config_snapshot": config,
    }

    paths = resolve_project_paths(config, project_root)
    manifest_path = paths["state_dir"] / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic Slippi replay manifest.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.yaml")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    manifest = build_manifest(config, config_path.parent)
    print(
        f"Manifest generated for {manifest['target_character']}: "
        f"listed={manifest['total_listed']}, prefiltered_dropped={manifest['prefiltered_dropped']}, "
        f"kept={manifest['total_kept']}, val={manifest['val_count']}, train={manifest['train_count']}"
    )


if __name__ == "__main__":
    main()
