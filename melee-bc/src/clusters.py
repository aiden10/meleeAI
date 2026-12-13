"""Fit symmetric data-driven main stick clusters from real .slp replays."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import peppi_py
from huggingface_hub import hf_hub_download
from sklearn.cluster import KMeans
from tqdm import tqdm

from src.constants import CHARACTER_INFO, build_stage_maps
from src.manifest import atomic_write_json, load_config, resolve_project_paths

VERTICAL_AXIS_CENTROIDS: List[Tuple[float, float]] = [
    (0.0, 0.55),
    (0.0, 1.0),
    (0.0, -0.55),
    (0.0, -1.0),
]


def _extract_stick_xy_from_slp(
    slp_path: Path,
    target_ext_id: int,
    slp_stage_whitelist: Dict[int, int],
) -> Optional[np.ndarray]:
    try:
        game = peppi_py.read_slippi(str(slp_path))
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return None

    start = game.start
    if getattr(start, "is_teams", False):
        return None
    players = getattr(start, "players", None)
    if players is None or len(players) != 2:
        return None
    if int(start.stage) not in slp_stage_whitelist:
        return None
    if game.frames is None or len(game.frames.ports) != 2:
        return None

    fids = game.frames.id.to_numpy(zero_copy_only=False)
    valid_mask = fids >= 0
    if int(valid_mask.sum()) < 600:
        return None

    pts_list: List[np.ndarray] = []
    for idx, pl in enumerate(players):
        if int(pl.character) != target_ext_id:
            continue
        pre = game.frames.ports[idx].leader.pre
        jx = pre.joystick.x.to_numpy(zero_copy_only=False).astype(np.float32)[valid_mask]
        jy = pre.joystick.y.to_numpy(zero_copy_only=False).astype(np.float32)[valid_mask]
        finite = np.isfinite(jx) & np.isfinite(jy)
        if not np.any(finite):
            continue
        pts_list.append(np.stack([jx[finite], jy[finite]], axis=-1))

    if not pts_list:
        return None
    return np.concatenate(pts_list, axis=0)


def fit_symmetric_stick_clusters(
    config: Dict[str, Any],
    project_root: Path,
    num_replays: int = 200,
    k_half: int = 16,
    neutral_radius: float = 0.25,
    x_axis_margin: float = 0.05,
    max_kmeans_points: int = 500_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Download a sample of replays, fit symmetric right-half k-means centroids, mirror to left, and clean up."""
    paths = resolve_project_paths(config, project_root)
    with open(paths["state_dir"] / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    sample_files: List[str] = manifest["train_files"][:num_replays]
    repo_id = config["hf_repo_id"]
    stage_maps = build_stage_maps(config["stages"])
    slp_to_idx: Dict[int, int] = stage_maps["slp_to_idx"]  # type: ignore[assignment]
    target_char = config["target_character"].upper()
    target_ext_id = int(CHARACTER_INFO[target_char]["slp_external_id"])  # type: ignore[arg-type]

    tmp_dir = paths["tmp_raw_dir"]
    tmp_cache = tmp_dir / "_hf_cache"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_right_pts: List[np.ndarray] = []
    parsed = 0
    chunk_size = 50

    try:
        for start_i in range(0, len(sample_files), chunk_size):
            chunk = sample_files[start_i : start_i + chunk_size]
            for child in tmp_dir.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            tmp_cache.mkdir(parents=True, exist_ok=True)

            def _dl(rel_p: str) -> Optional[Path]:
                try:
                    return Path(
                        hf_hub_download(
                            repo_id=repo_id,
                            filename=rel_p,
                            repo_type="dataset",
                            local_dir=str(tmp_dir),
                            cache_dir=str(tmp_cache),
                        )
                    )
                except Exception:
                    return None

            local_files: List[Path] = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_dl, rp) for rp in chunk]
                for fut in tqdm(
                    as_completed(futs),
                    total=len(futs),
                    desc=f"Cluster sample {start_i}..{start_i + len(chunk)}",
                ):
                    lp = fut.result()
                    if lp is not None:
                        local_files.append(lp)

            for lp in local_files:
                xy = _extract_stick_xy_from_slp(lp, target_ext_id, slp_to_idx)
                if xy is None:
                    continue
                parsed += 1
                r = np.hypot(xy[:, 0], xy[:, 1])
                abs_x = np.abs(xy[:, 0])
                # Fold left+right non-neutral off-axis points into right half-plane for cleaner symmetric fit
                mask = (r >= neutral_radius) & (abs_x >= x_axis_margin)
                if np.any(mask):
                    folded = np.stack([abs_x[mask], xy[mask, 1]], axis=-1)
                    all_right_pts.append(folded)
    finally:
        if tmp_dir.exists():
            for child in tmp_dir.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        default_hf = Path.home() / ".cache" / "huggingface" / "hub" / f"datasets--{repo_id.replace('/', '--')}"
        if default_hf.exists():
            shutil.rmtree(default_hf, ignore_errors=True)

    if not all_right_pts:
        raise RuntimeError("No stick coordinates extracted for cluster fitting.")

    pts = np.concatenate(all_right_pts, axis=0)
    rng = np.random.default_rng(seed)
    if len(pts) > max_kmeans_points:
        sel = rng.choice(len(pts), size=max_kmeans_points, replace=False)
        pts_fit = pts[sel]
    else:
        pts_fit = pts

    print(f"Fitting KMeans(k_half={k_half}) on {len(pts_fit):,} right-folded stick points from {parsed} replays...")
    km = KMeans(n_clusters=k_half, random_state=seed, n_init=10)
    km.fit(pts_fit)
    centers = km.cluster_centers_.astype(np.float64)
    # Clamp centroids strictly inside [-1, 1] and x >= x_axis_margin
    centers[:, 0] = np.clip(centers[:, 0], x_axis_margin, 1.0)
    centers[:, 1] = np.clip(centers[:, 1], -1.0, 1.0)

    # Sort deterministically by angle then radius
    order = sorted(
        range(k_half),
        key=lambda i: (math.atan2(centers[i, 1], centers[i, 0]), math.hypot(centers[i, 0], centers[i, 1])),
    )
    right_centers = [(round(float(centers[i, 0]), 5), round(float(centers[i, 1]), 5)) for i in order]

    centroids: List[List[float]] = [[0.0, 0.0]]
    for ax_x, ax_y in VERTICAL_AXIS_CENTROIDS:
        centroids.append([ax_x, ax_y])
    right_offset = len(centroids)
    for rx, ry in right_centers:
        centroids.append([rx, ry])
    left_offset = len(centroids)
    for rx, ry in right_centers:
        centroids.append([-rx, ry])

    num_classes = len(centroids)
    mirror_map = list(range(num_classes))
    for k in range(k_half):
        mirror_map[right_offset + k] = left_offset + k
        mirror_map[left_offset + k] = right_offset + k

    # Sanity verify exact symmetry and involution
    for c in range(num_classes):
        mc = mirror_map[c]
        assert mirror_map[mc] == c
        assert abs(centroids[mc][0] + centroids[c][0]) < 1e-6
        assert abs(centroids[mc][1] - centroids[c][1]) < 1e-6

    payload = {
        "num_classes": num_classes,
        "k_half": k_half,
        "k_axis": len(VERTICAL_AXIS_CENTROIDS),
        "neutral_radius": neutral_radius,
        "replays_sampled": parsed,
        "points_fitted": int(len(pts_fit)),
        "centroids": centroids,
        "mirror_map": mirror_map,
    }
    out_path = paths["state_dir"] / "stick_clusters.json"
    atomic_write_json(out_path, payload)
    print(f"Saved {num_classes} symmetric stick clusters to {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit symmetric data-driven main stick clusters.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.yaml")
    parser.add_argument("--num-replays", type=int, default=200)
    parser.add_argument("--k-half", type=int, default=16)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    fit_symmetric_stick_clusters(
        config=config,
        project_root=config_path.parent,
        num_replays=args.num_replays,
        k_half=args.k_half,
    )


if __name__ == "__main__":
    main()
