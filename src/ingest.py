"""Batch downloader -> peppi-py parser -> compact v2 .pt shard writer -> cleanup."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import peppi_py
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from src.constants import (
    CHARACTER_INFO,
    CONT_DIM,
    HF_MULTICHAR_DIRS,
    TRIGGER_THRESHOLD,
    build_stage_maps,
    load_stick_clusters,
)
from src.encoding import (
    clamp_opp_char_ids,
    compute_finite_diff_velocities,
    encode_buttons,
    encode_frame_arrays,
    quantize_cstick,
    quantize_main_stick,
)
from src.manifest import load_config, resolve_project_paths

HALO_STATES = (12, 13)  # ON_HALO_WAIT, ON_HALO_DESCENT


def _arrow_to_numpy(arr: Any, dtype: np.dtype, fill_nan: Optional[float] = None) -> np.ndarray:
    np_arr = arr.to_numpy(zero_copy_only=False).astype(dtype, copy=False)
    if fill_nan is not None:
        np_arr = np.nan_to_num(np_arr, nan=fill_nan)
    return np_arr


def _extract_post_dict(post: Any, indices: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    x = _arrow_to_numpy(post.position.x, np.float32)[indices]
    y = _arrow_to_numpy(post.position.y, np.float32)[indices]
    percent = _arrow_to_numpy(post.percent, np.float32)[indices]
    stocks = _arrow_to_numpy(post.stocks, np.float32)[indices]
    shield = _arrow_to_numpy(post.shield, np.float32)[indices]
    state = _arrow_to_numpy(post.state, np.int64)[indices]
    character = _arrow_to_numpy(post.character, np.int64)[indices]

    if post.state_age is not None:
        action_frame = _arrow_to_numpy(post.state_age, np.float32, fill_nan=0.0)[indices]
    else:
        action_frame = np.zeros(len(indices), dtype=np.float32)

    if post.jumps is not None:
        jumps = _arrow_to_numpy(post.jumps, np.float32, fill_nan=0.0)[indices]
    else:
        jumps = np.zeros(len(indices), dtype=np.float32)

    direction = _arrow_to_numpy(post.direction, np.float32)[indices]
    facing = (direction > 0.0).astype(np.float32)

    if post.airborne is not None:
        airborne = _arrow_to_numpy(post.airborne, np.uint8)[indices]
        on_ground = (airborne == 0).astype(np.float32)
    else:
        on_ground = np.ones(len(indices), dtype=np.float32)

    if post.hurtbox_state is not None:
        hurtbox = _arrow_to_numpy(post.hurtbox_state, np.uint8)[indices]
        invuln = (hurtbox != 0).astype(np.float32)
    elif post.state_flags is not None and len(post.state_flags) >= 2:
        flags_b1 = _arrow_to_numpy(post.state_flags[1], np.uint8)[indices]
        untouchable = (flags_b1 & 0x04) != 0
        halo = (state == HALO_STATES[0]) | (state == HALO_STATES[1])
        invuln = (untouchable | halo).astype(np.float32)
    else:
        halo = (state == HALO_STATES[0]) | (state == HALO_STATES[1])
        invuln = halo.astype(np.float32)

    if post.misc_as is not None:
        misc_as = _arrow_to_numpy(post.misc_as, np.float32, fill_nan=0.0)[indices]
        misc_as = np.where(np.isfinite(misc_as), misc_as, np.float32(0.0))
    else:
        misc_as = np.zeros(len(indices), dtype=np.float32)

    for arr in (x, y, percent, stocks, shield, action_frame, jumps):
        if not np.all(np.isfinite(arr)):
            return None

    return {
        "x": x,
        "y": y,
        "percent": percent,
        "stocks": stocks,
        "shield": shield,
        "action_frame": action_frame,
        "jumps": jumps,
        "facing": facing,
        "on_ground": on_ground,
        "invuln": invuln,
        "state": state,
        "character": character,
        "misc_as": misc_as,
    }


def _extract_pre_dict(pre: Any, indices: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    joy_x = _arrow_to_numpy(pre.joystick.x, np.float32)[indices]
    joy_y = _arrow_to_numpy(pre.joystick.y, np.float32)[indices]
    c_x = _arrow_to_numpy(pre.cstick.x, np.float32)[indices]
    c_y = _arrow_to_numpy(pre.cstick.y, np.float32)[indices]
    btn_phys = _arrow_to_numpy(pre.buttons_physical, np.uint32)[indices]
    trig_l = _arrow_to_numpy(pre.triggers_physical.l, np.float32)[indices]
    trig_r = _arrow_to_numpy(pre.triggers_physical.r, np.float32)[indices]

    for arr in (joy_x, joy_y, c_x, c_y, trig_l, trig_r):
        if not np.all(np.isfinite(arr)):
            return None

    return {
        "joy_x": joy_x,
        "joy_y": joy_y,
        "c_x": c_x,
        "c_y": c_y,
        "btn_phys": btn_phys,
        "trig_l": trig_l,
        "trig_r": trig_r,
    }


def _dedup_and_filter_frame_indices(frame_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deduplicate rollback frames (keep last occurrence), keep frame_id >= 0, sort ascending."""
    if len(frame_ids) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32)
    _, rev_first = np.unique(frame_ids[::-1], return_index=True)
    keep_idx = (len(frame_ids) - 1) - rev_first
    keep_idx.sort()
    kept_ids = frame_ids[keep_idx]
    mask = kept_ids >= 0
    return keep_idx[mask], kept_ids[mask]


def _contiguous_spans(frame_ids: np.ndarray, min_len: int) -> List[slice]:
    """Return contiguous slices where frame_ids increment by 1 and length >= min_len."""
    if len(frame_ids) < min_len:
        return []
    breaks = np.where(np.diff(frame_ids) != 1)[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(frame_ids)]))
    return [slice(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def parse_replay(
    slp_path: Path,
    config: Dict[str, Any],
    stage_maps: Dict[str, object],
    stick_centroids: Optional[np.ndarray] = None,
    hf_dir_override: Optional[str] = None,
) -> Tuple[List[Dict[str, np.ndarray]], Optional[str]]:
    """Parse and validate a single .slp file into 0, 1, or 2 (ditto) v2/Phase-C trajectories."""
    try:
        game = peppi_py.read_slippi(str(slp_path))
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return [], "parse_error"

    start = game.start
    if getattr(start, "is_teams", False):
        return [], "teams_or_doubles"

    players = getattr(start, "players", None)
    if players is None or len(players) != 2:
        return [], "not_2_players"

    stage_id = int(start.stage)
    slp_to_idx: Dict[int, int] = stage_maps["slp_to_idx"]  # type: ignore[assignment]
    if stage_id not in slp_to_idx:
        return [], f"non_whitelisted_stage_{stage_id}"
    stage_idx = slp_to_idx[stage_id]
    edge_x = float(stage_maps["idx_to_edge_x"][stage_idx])  # type: ignore[index]
    bottom_bz = float(stage_maps["idx_to_bottom_bz"][stage_idx])  # type: ignore[index]

    if hf_dir_override is not None:
        mc_info = HF_MULTICHAR_DIRS[hf_dir_override]
        allowed_ext_ids = tuple(int(x) for x in mc_info["ext_ids"])  # type: ignore[union-attr]
        allowed_int_ids = tuple(int(x) for x in mc_info["int_ids"])  # type: ignore[union-attr]
        max_jumps = int(mc_info["max_jumps"])  # type: ignore[arg-type]
        allow_follower = bool(mc_info["allow_follower"])
    else:
        target_char = config["target_character"].upper()
        char_info = CHARACTER_INFO[target_char]
        allowed_ext_ids = (int(char_info["slp_external_id"]),)  # type: ignore[arg-type]
        allowed_int_ids = (int(char_info["internal_id"]),)  # type: ignore[arg-type]
        max_jumps = int(char_info["max_jumps"])  # type: ignore[arg-type]
        allow_follower = False

    trigger_threshold = float(config["ingest"].get("trigger_threshold", TRIGGER_THRESHOLD))

    frames = game.frames
    if frames is None or len(frames.ports) != 2:
        return [], "missing_frames_or_ports"

    raw_fids = _arrow_to_numpy(frames.id, np.int32)
    keep_idx, fids = _dedup_and_filter_frame_indices(raw_fids)
    min_usable = int(config["ingest"]["min_usable_frames"])
    delay = int(config["ingest"]["reaction_delay_frames"])

    if len(fids) < min_usable:
        return [], "too_short"

    target_port_indices = [i for i, pl in enumerate(players) if int(pl.character) in allowed_ext_ids]
    if not target_port_indices:
        return [], "target_char_missing"

    post_by_port: Dict[int, Dict[str, np.ndarray]] = {}
    for p_idx in range(2):
        port_data = frames.ports[p_idx]
        if not allow_follower and p_idx in target_port_indices and getattr(port_data, "follower", None) is not None:
            return [], "target_has_follower"
        post_dict = _extract_post_dict(port_data.leader.post, keep_idx)
        if post_dict is None:
            return [], "nan_in_post"
        post_by_port[p_idx] = post_dict

    spans = _contiguous_spans(fids, min_usable)
    if not spans:
        return [], "no_contiguous_span"

    trajectories: List[Dict[str, np.ndarray]] = []
    skipped_reason: Optional[str] = None

    for self_idx in target_port_indices:
        opp_idx = 1 - self_idx
        self_post_full = post_by_port[self_idx]
        opp_post_full = post_by_port[opp_idx]

        if not np.all(np.isin(self_post_full["character"], allowed_int_ids)):
            skipped_reason = "mid_match_char_swap"
            continue

        pre_full = _extract_pre_dict(frames.ports[self_idx].leader.pre, keep_idx)
        if pre_full is None:
            skipped_reason = "nan_in_pre"
            continue

        for sp in spans:
            span_len = sp.stop - sp.start
            if span_len <= delay:
                continue

            sx = self_post_full["x"][sp]
            sy = self_post_full["y"][sp]
            s_gnd = self_post_full["on_ground"][sp]
            s_vx_air, s_vx_gnd, s_vy = compute_finite_diff_velocities(sx, sy, s_gnd)

            ox = opp_post_full["x"][sp]
            oy = opp_post_full["y"][sp]
            o_gnd = opp_post_full["on_ground"][sp]
            o_vx_air, o_vx_gnd, o_vy = compute_finite_diff_velocities(ox, oy, o_gnd)

            obs_end = span_len - delay
            cont, self_action, opp_action, stage_arr = encode_frame_arrays(
                self_x=sx[:obs_end],
                self_y=sy[:obs_end],
                self_percent=self_post_full["percent"][sp][:obs_end],
                self_stocks=self_post_full["stocks"][sp][:obs_end],
                self_shield=self_post_full["shield"][sp][:obs_end],
                self_action_frame=self_post_full["action_frame"][sp][:obs_end],
                self_speed_air_x=s_vx_air[:obs_end],
                self_speed_ground_x=s_vx_gnd[:obs_end],
                self_speed_y=s_vy[:obs_end],
                self_jumps_left=self_post_full["jumps"][sp][:obs_end],
                self_facing=self_post_full["facing"][sp][:obs_end],
                self_on_ground=s_gnd[:obs_end],
                self_invuln=self_post_full["invuln"][sp][:obs_end],
                self_state=self_post_full["state"][sp][:obs_end],
                opp_x=ox[:obs_end],
                opp_y=oy[:obs_end],
                opp_percent=opp_post_full["percent"][sp][:obs_end],
                opp_stocks=opp_post_full["stocks"][sp][:obs_end],
                opp_shield=opp_post_full["shield"][sp][:obs_end],
                opp_action_frame=opp_post_full["action_frame"][sp][:obs_end],
                opp_speed_air_x=o_vx_air[:obs_end],
                opp_speed_ground_x=o_vx_gnd[:obs_end],
                opp_speed_y=o_vy[:obs_end],
                opp_facing=opp_post_full["facing"][sp][:obs_end],
                opp_on_ground=o_gnd[:obs_end],
                opp_invuln=opp_post_full["invuln"][sp][:obs_end],
                opp_state=opp_post_full["state"][sp][:obs_end],
                stage_idx=stage_idx,
                stage_edge_x=edge_x,
                max_jumps=max_jumps,
                opp_jumps_left=opp_post_full["jumps"][sp][:obs_end],
                cont_dim=int(config["model"].get("cont_dim", CONT_DIM)),
                stage_bottom_bz=bottom_bz,
                self_hitstun=self_post_full["misc_as"][sp][:obs_end],
                opp_hitstun=opp_post_full["misc_as"][sp][:obs_end],
            )

            if not np.all(np.isfinite(cont)):
                skipped_reason = "nan_after_encode"
                continue

            self_char = clamp_opp_char_ids(self_post_full["character"][sp][:obs_end])
            opp_char = clamp_opp_char_ids(opp_post_full["character"][sp][:obs_end])

            # Quantize entire span once: pre[t] -> prev_action at frame t; pre[t + delay] -> target at frame t
            all_main = quantize_main_stick(pre_full["joy_x"][sp], pre_full["joy_y"][sp], centroids=stick_centroids)
            all_cstick = quantize_cstick(pre_full["c_x"][sp], pre_full["c_y"][sp])
            all_buttons = encode_buttons(
                pre_full["btn_phys"][sp],
                pre_full["trig_l"][sp],
                pre_full["trig_r"][sp],
                trigger_threshold=trigger_threshold,
            )

            trajectories.append(
                {
                    "cont": cont.astype(np.float16),
                    "self_action": self_action,
                    "opp_action": opp_action,
                    "self_char": self_char,
                    "opp_char": opp_char,
                    "stage_idx": stage_arr,
                    "prev_main": all_main[:obs_end],
                    "prev_cstick": all_cstick[:obs_end],
                    "prev_buttons": all_buttons[:obs_end],
                    "target_main": all_main[delay:],
                    "target_cstick": all_cstick[delay:],
                    "target_buttons": all_buttons[delay:],
                }
            )

    if not trajectories:
        return [], skipped_reason or "no_valid_trajectories"
    return trajectories, None


def _clear_directory(path: Path) -> None:
    if path.exists():
        for child in path.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass


def _cleanup_hf_cache(repo_id: str, local_cache_dir: Path) -> None:
    _clear_directory(local_cache_dir)
    if local_cache_dir.exists():
        shutil.rmtree(local_cache_dir, ignore_errors=True)
    default_hf_repo_cache = (
        Path.home() / ".cache" / "huggingface" / "hub" / f"datasets--{repo_id.replace('/', '--')}"
    )
    if default_hf_repo_cache.exists():
        shutil.rmtree(default_hf_repo_cache, ignore_errors=True)


def ingest_batch(
    file_paths: List[str],
    output_shard_path: Path,
    config: Dict[str, Any],
    project_root: Path,
    show_progress: bool = True,
    download_workers: int = 4,
    multichar: bool = False,
) -> Dict[str, Any]:
    """Download a batch of .slp files, parse into one compact v2 .pt shard, and clean up raw files."""
    paths = resolve_project_paths(config, project_root)
    tmp_raw_dir = paths["tmp_raw_dir"]
    tmp_cache_dir = tmp_raw_dir / "_hf_cache"
    tmp_raw_dir.mkdir(parents=True, exist_ok=True)
    output_shard_path.parent.mkdir(parents=True, exist_ok=True)

    repo_id = config["hf_repo_id"]
    stage_maps = build_stage_maps(config["stages"])
    cluster_path = paths["state_dir"] / "stick_clusters.json"
    stick_centroids, _ = load_stick_clusters(cluster_path if cluster_path.is_file() else None)

    all_trajs: List[Dict[str, np.ndarray]] = []
    skip_counts: Counter[str] = Counter()
    parsed_replays = 0

    try:
        _clear_directory(tmp_raw_dir)
        tmp_cache_dir.mkdir(parents=True, exist_ok=True)

        def _download_one(rel_p: str) -> Tuple[str, Optional[Path], Optional[str]]:
            for attempt in range(2):
                try:
                    lf = Path(
                        hf_hub_download(
                            repo_id=repo_id,
                            filename=rel_p,
                            repo_type="dataset",
                            local_dir=str(tmp_raw_dir),
                            cache_dir=str(tmp_cache_dir),
                        )
                    )
                    return rel_p, lf, None
                except Exception as exc:
                    if attempt == 1:
                        return rel_p, None, f"download_error:{type(exc).__name__}"
            return rel_p, None, "download_error:Unknown"

        # Preserve deterministic replay ordering by mapping rel_path -> local_path
        downloaded_map: Dict[str, Optional[Path]] = {}
        with ThreadPoolExecutor(max_workers=max(1, int(download_workers))) as pool:
            futs = [pool.submit(_download_one, rp) for rp in file_paths]
            for fut in tqdm(
                as_completed(futs),
                total=len(futs),
                desc=f"Ingest -> {output_shard_path.name}",
                disable=not show_progress,
            ):
                rp, lf, err = fut.result()
                if err is not None:
                    skip_counts[err] += 1
                    downloaded_map[rp] = None
                else:
                    downloaded_map[rp] = lf

        for rp in file_paths:
            local_file = downloaded_map.get(rp)
            if local_file is None:
                continue
            hf_dir_ovr = rp.split("/", 1)[0] if multichar else None
            trajs, reason = parse_replay(
                local_file,
                config,
                stage_maps,
                stick_centroids=stick_centroids,
                hf_dir_override=hf_dir_ovr,
            )
            if reason is not None:
                skip_counts[reason] += 1
            else:
                parsed_replays += 1
                all_trajs.extend(trajs)
    finally:
        _cleanup_hf_cache(repo_id, tmp_cache_dir)
        _clear_directory(tmp_raw_dir)

    total_frames = sum(len(t["cont"]) for t in all_trajs)
    if all_trajs:
        replay_starts = [0]
        for t in all_trajs:
            replay_starts.append(replay_starts[-1] + len(t["cont"]))

        shard = {
            "cont": torch.from_numpy(np.concatenate([t["cont"] for t in all_trajs], axis=0)),
            "self_action": torch.from_numpy(np.concatenate([t["self_action"] for t in all_trajs], axis=0)),
            "opp_action": torch.from_numpy(np.concatenate([t["opp_action"] for t in all_trajs], axis=0)),
            "self_char": torch.from_numpy(np.concatenate([t["self_char"] for t in all_trajs], axis=0)),
            "opp_char": torch.from_numpy(np.concatenate([t["opp_char"] for t in all_trajs], axis=0)),
            "stage_idx": torch.from_numpy(np.concatenate([t["stage_idx"] for t in all_trajs], axis=0)),
            "prev_main": torch.from_numpy(np.concatenate([t["prev_main"] for t in all_trajs], axis=0)),
            "prev_cstick": torch.from_numpy(np.concatenate([t["prev_cstick"] for t in all_trajs], axis=0)),
            "prev_buttons": torch.from_numpy(np.concatenate([t["prev_buttons"] for t in all_trajs], axis=0)),
            "target_main": torch.from_numpy(np.concatenate([t["target_main"] for t in all_trajs], axis=0)),
            "target_cstick": torch.from_numpy(np.concatenate([t["target_cstick"] for t in all_trajs], axis=0)),
            "target_buttons": torch.from_numpy(np.concatenate([t["target_buttons"] for t in all_trajs], axis=0)),
            "replay_starts": torch.tensor(replay_starts, dtype=torch.int64),
        }
        tmp_out = output_shard_path.with_suffix(".pt.tmp")
        torch.save(shard, tmp_out)
        os.replace(tmp_out, output_shard_path)

    return {
        "attempted": len(file_paths),
        "parsed_replays": parsed_replays,
        "trajectories": len(all_trajs),
        "frames": total_frames,
        "skipped_reasons": dict(skip_counts),
        "shard_written": bool(all_trajs),
    }


def reingest_full_dataset(config: Dict[str, Any], project_root: Path, workers: int = 4) -> None:
    """Clear old shards and re-ingest locked val + full train split into v2 shards once."""
    paths = resolve_project_paths(config, project_root)
    with open(paths["state_dir"] / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    cluster_path = paths["state_dir"] / "stick_clusters.json"
    if not cluster_path.is_file():
        raise RuntimeError(f"Missing {cluster_path}; fit symmetric stick clusters before re-ingesting.")

    val_dir = paths["val_shards_dir"]
    train_dir = paths["train_shards_dir"]
    val_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    # Remove old v1 shards before writing v2 shards
    for d in (val_dir, train_dir):
        for old_pt in d.glob("*.pt"):
            old_pt.unlink()

    val_files: List[str] = manifest["val_files"]
    val_chunk = int(config["ingest"]["val_chunk_size"])
    val_total_frames = 0
    val_shard_idx = 0
    for s in range(0, len(val_files), val_chunk):
        chunk = val_files[s : s + val_chunk]
        out_p = val_dir / f"val_{val_shard_idx:04d}.pt"
        stats = ingest_batch(chunk, out_p, config, project_root, download_workers=workers)
        print(f"Val {val_shard_idx:04d} ({s}..{s + len(chunk)}/{len(val_files)}): {stats}")
        if stats["shard_written"]:
            val_shard_idx += 1
            val_total_frames += stats["frames"]

    train_files: List[str] = manifest["train_files"]
    train_chunk = int(config["ingest"]["batch_size"])
    train_total_frames = 0
    train_shard_idx = 0
    for s in range(0, len(train_files), train_chunk):
        chunk = train_files[s : s + train_chunk]
        out_p = train_dir / f"batch_{train_shard_idx:04d}.pt"
        stats = ingest_batch(chunk, out_p, config, project_root, download_workers=workers)
        print(f"Train {train_shard_idx:04d} ({s}..{s + len(chunk)}/{len(train_files)}): {stats}")
        if stats["shard_written"]:
            train_shard_idx += 1
            train_total_frames += stats["frames"]

    print(
        f"Re-ingest COMPLETE: val_shards={val_shard_idx} ({val_total_frames:,} frames), "
        f"train_shards={train_shard_idx} ({train_total_frames:,} frames)"
    )


def ingest_pretrain_dataset(
    config: Dict[str, Any],
    project_root: Path,
    workers: int = 4,
    chunk_size: int = 50,
) -> None:
    """Resumably ingest Phase C multi-char replays into character-balanced .pt shards (round-robin across all 25 chars)."""
    paths = resolve_project_paths(config, project_root)
    pm_path = paths["state_dir"] / "pretrain_manifest.json"
    if not pm_path.is_file():
        raise RuntimeError(f"Missing {pm_path}; run `python -m src.manifest --pretrain` first.")
    cluster_path = paths["state_dir"] / "stick_clusters.json"
    if not cluster_path.is_file():
        raise RuntimeError(f"Missing {cluster_path}; fit symmetric stick clusters before ingesting.")

    with open(pm_path, "r", encoding="utf-8") as f:
        pm = json.load(f)

    pretrain_dir = paths["pretrain_shards_dir"]
    pretrain_dir.mkdir(parents=True, exist_ok=True)

    # Interleave files round-robin across all 25 characters so every shard is roster-balanced
    by_char: Dict[str, List[str]] = pm["by_character"]
    sorted_chars = sorted(by_char.keys())
    max_len = max((len(by_char[c]) for c in sorted_chars), default=0)
    interleaved: List[str] = []
    for i in range(max_len):
        for c in sorted_chars:
            if i < len(by_char[c]):
                interleaved.append(by_char[c][i])

    total_frames = 0
    total_replays = 0
    total_trajs = 0
    n_chunks = (len(interleaved) + int(chunk_size) - 1) // int(chunk_size)

    for shard_idx, s in enumerate(range(0, len(interleaved), int(chunk_size))):
        chunk = interleaved[s : s + int(chunk_size)]
        out_p = pretrain_dir / f"pretrain_{shard_idx:04d}.pt"
        if out_p.exists():
            existing = torch.load(out_p, map_location="cpu", weights_only=True)
            n_f = int(existing["cont"].shape[0])
            n_t = max(0, len(existing["replay_starts"]) - 1)
            total_frames += n_f
            total_trajs += n_t
            continue

        stats = ingest_batch(
            chunk,
            out_p,
            config,
            project_root,
            show_progress=False,
            download_workers=workers,
            multichar=True,
        )
        total_frames += stats["frames"]
        total_replays += stats["parsed_replays"]
        total_trajs += stats["trajectories"]
        if (shard_idx + 1) % 5 == 0 or (shard_idx + 1) == n_chunks:
            print(
                f"[Pretrain Ingest] shard {shard_idx + 1:3d}/{n_chunks}: "
                f"batch_parsed={stats['parsed_replays']}/{stats['attempted']}, "
                f"batch_frames={stats['frames']:,}, cum_frames={total_frames:,}, "
                f"skips={stats['skipped_reasons']}"
            )

    print(
        f"Multi-char pretrain ingest COMPLETE: shards={n_chunks}, "
        f"newly_parsed={total_replays:,}, trajectories={total_trajs:,}, frames={total_frames:,}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Slippi replays into compact v2/Phase-C .pt shards.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.yaml")
    parser.add_argument("--reingest-all", action="store_true", help="Re-ingest entire locked val + train manifest.")
    parser.add_argument("--ingest-pretrain", action="store_true", help="Ingest Phase C multi-char pretrain manifest.")
    parser.add_argument("--chunk-size", type=int, default=50, help="Files per pretrain shard chunk.")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    project_root = config_path.parent

    if args.reingest_all:
        reingest_full_dataset(config, project_root, workers=args.workers)
        return

    if args.ingest_pretrain:
        ingest_pretrain_dataset(config, project_root, workers=args.workers, chunk_size=args.chunk_size)
        return

    if args.output is None:
        raise SystemExit("Provide --output <path> or --reingest-all")

    paths = resolve_project_paths(config, project_root)
    with open(paths["state_dir"] / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files = manifest["train_files"] if args.split == "train" else manifest["val_files"]
    batch_files = files[args.start_idx : args.start_idx + args.count]
    out_path = args.output if args.output.is_absolute() else (project_root / args.output)
    stats = ingest_batch(batch_files, out_path, config, project_root, download_workers=args.workers)
    print("Ingest stats:", stats)


if __name__ == "__main__":
    main()
