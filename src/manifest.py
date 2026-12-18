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

from src.constants import CHARACTER_INFO, HF_MULTICHAR_DIRS, build_stage_maps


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
        "pretrain_shards_dir": base_dir / paths_cfg["shards_dir"] / "pretrain",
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


def build_pretrain_manifest(
    config: Dict[str, Any],
    project_root: Path,
    per_char_cap: int = 220,
) -> Dict[str, Any]:
    """Sample up to per_char_cap .slp files from each of the 25 character folders, excluding locked val files."""
    repo_id = config["hf_repo_id"]
    seed = int(config["seed"])
    stage_maps = build_stage_maps(config["stages"])
    non_whitelisted_tags: tuple[str, ...] = stage_maps["non_whitelisted_filename_tags"]  # type: ignore[assignment]

    paths = resolve_project_paths(config, project_root)
    excluded_val: set[str] = set()
    main_manifest_path = paths["state_dir"] / "manifest.json"
    if main_manifest_path.is_file():
        with open(main_manifest_path, "r", encoding="utf-8") as f:
            main_m = json.load(f)
        excluded_val = set(main_m.get("val_files", []))

    api = HfApi()
    by_character: Dict[str, List[str]] = {}
    stats_by_character: Dict[str, Dict[str, int]] = {}
    all_selected: List[str] = []

    for idx, hf_dir in enumerate(sorted(HF_MULTICHAR_DIRS.keys())):
        rng = random.Random(seed + 1000 + idx)
        top_entries = list(
            api.list_repo_tree(
                repo_id=repo_id,
                path_in_repo=hf_dir,
                repo_type="dataset",
                recursive=False,
            )
        )
        direct_slp: List[str] = []
        subdirs: List[str] = []
        for entry in top_entries:
            ep = getattr(entry, "path", None)
            if not ep:
                continue
            if ep.lower().endswith(".slp"):
                direct_slp.append(ep)
            elif "." not in Path(ep).name:
                subdirs.append(ep)

        candidates: List[str] = list(direct_slp)
        if subdirs:
            subdirs.sort()
            rng.shuffle(subdirs)
            # Sample enough batch_XX subdirs to have >= 3x cap candidates (avoids listing 100k+ Fox files)
            target_pool = max(int(per_char_cap) * 4, 1200)
            for sd in subdirs:
                sub_entries = api.list_repo_tree(
                    repo_id=repo_id,
                    path_in_repo=sd,
                    repo_type="dataset",
                    recursive=True,
                )
                for se in sub_entries:
                    sp = getattr(se, "path", None)
                    if sp and sp.lower().endswith(".slp"):
                        candidates.append(sp)
                if len(candidates) >= target_pool:
                    break

        candidates.sort()
        kept: List[str] = []
        dropped_stage = 0
        dropped_val = 0
        for rp in candidates:
            if rp in excluded_val:
                dropped_val += 1
                continue
            if _should_drop_by_filename(Path(rp).name, non_whitelisted_tags):
                dropped_stage += 1
                continue
            kept.append(rp)

        rng.shuffle(kept)
        selected = kept[: int(per_char_cap)]
        by_character[hf_dir] = selected
        stats_by_character[hf_dir] = {
            "candidates": len(candidates),
            "dropped_stage": dropped_stage,
            "dropped_val": dropped_val,
            "selected": len(selected),
        }
        all_selected.extend(selected)
        print(
            f"  [{idx + 1:2d}/25] {hf_dir:14s}: selected={len(selected):3d} "
            f"(pool={len(candidates):5d}, stage_drop={dropped_stage:3d}, val_excl={dropped_val})"
        )

    pretrain_manifest = {
        "repo_id": repo_id,
        "seed": seed,
        "per_char_cap": int(per_char_cap),
        "num_characters": len(by_character),
        "total_files": len(all_selected),
        "excluded_val_set_size": len(excluded_val),
        "stats_by_character": stats_by_character,
        "by_character": by_character,
    }
    out_path = paths["state_dir"] / "pretrain_manifest.json"
    atomic_write_json(out_path, pretrain_manifest)
    return pretrain_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic Slippi replay manifest.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.yaml")
    parser.add_argument("--pretrain", action="store_true", help="Build Phase C multi-character pretrain manifest.")
    parser.add_argument("--per-char-cap", type=int, default=220, help="Max replays per character folder for pretrain.")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    if args.pretrain:
        pm = build_pretrain_manifest(config, config_path.parent, per_char_cap=args.per_char_cap)
        print(
            f"Pretrain manifest generated: {pm['num_characters']} folders, "
            f"total_files={pm['total_files']} (per_char_cap={pm['per_char_cap']}, "
            f"excluded_val_set={pm['excluded_val_set_size']})"
        )
        return

    manifest = build_manifest(config, config_path.parent)
    print(
        f"Manifest generated for {manifest['target_character']}: "
        f"listed={manifest['total_listed']}, prefiltered_dropped={manifest['prefiltered_dropped']}, "
        f"kept={manifest['total_kept']}, val={manifest['val_count']}, train={manifest['train_count']}"
    )


if __name__ == "__main__":
    main()
