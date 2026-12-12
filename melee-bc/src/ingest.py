"""Batch downloader -> peppi-py parser -> compact .pt shard writer -> cleanup."""

from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import peppi_py
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from src.constants import CHARACTER_INFO, build_stage_maps
from src.encoding import (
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
    }


def _extract_pre_dict(pre: Any, indices: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    joy_x = _arrow_to_numpy(pre.joystick.x, np.float32)[indices]
    joy_y = _arrow_to_numpy(pre.joystick.y, np.float32)[indices]
    c_x = _arrow_to_numpy(pre.cstick.x, np.float32)[indices]
    c_y = _arrow_to_numpy(pre.cstick.y, np.float32)[indices]
    btn_phys = _arrow_to_numpy(pre.buttons_physical, np.uint32)[indices]
    trig_l = _arrow_to_numpy(pre.triggers_physical.l, np.float32)[indices]
    trig_r = _arrow_to_numpy(pre.triggers_physical.r, np.float32)[indices]
    trig_log = _arrow_to_numpy(pre.triggers, np.float32)[indices] if pre.triggers is not None else None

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
        "trig_log": trig_log,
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
) -> Tuple[List[Dict[str, np.ndarray]], Optional[str]]:
    """Parse and validate a single .slp file into 0, 1, or 2 (ditto) trajectories."""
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

    target_char = config["target_character"].upper()
    char_info = CHARACTER_INFO[target_char]
    target_ext_id = int(char_info["slp_external_id"])  # type: ignore[arg-type]
    target_int_id = int(char_info["internal_id"])  # type: ignore[arg-type]
    max_jumps = int(char_info["max_jumps"])  # type: ignore[arg-type]

    frames = game.frames
    if frames is None or len(frames.ports) != 2:
        return [], "missing_frames_or_ports"

    raw_fids = _arrow_to_numpy(frames.id, np.int32)
    keep_idx, fids = _dedup_and_filter_frame_indices(raw_fids)
    min_usable = int(config["ingest"]["min_usable_frames"])
    delay = int(config["ingest"]["reaction_delay_frames"])

    if len(fids) < min_usable:
        return [], "too_short"

    # Locate candidate target ports by CSS external ID
    target_port_indices = [i for i, pl in enumerate(players) if int(pl.character) == target_ext_id]
    if not target_port_indices:
        return [], "target_char_missing"

    post_by_port: Dict[int, Dict[str, np.ndarray]] = {}
    for p_idx in range(2):
        port_data = frames.ports[p_idx]
        if p_idx in target_port_indices and getattr(port_data, "follower", None) is not None:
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

        # Reject Zelda/Sheik or mid-match character swap on target port
        if not np.all(self_post_full["character"] == target_int_id):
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

            # Slice contiguous span first, then compute finite-diff velocities within span
            sx = self_post_full["x"][sp]
            sy = self_post_full["y"][sp]
            s_gnd = self_post_full["on_ground"][sp]
            s_vx_air, s_vx_gnd, s_vy = compute_finite_diff_velocities(sx, sy, s_gnd)

            ox = opp_post_full["x"][sp]
            oy = opp_post_full["y"][sp]
            o_gnd = opp_post_full["on_ground"][sp]
            o_vx_air, o_vx_gnd, o_vy = compute_finite_diff_velocities(ox, oy, o_gnd)

            # Frame alignment: post[t] -> pre[t + delay]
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
            )

            if not np.all(np.isfinite(cont)):
                skipped_reason = "nan_after_encode"
                continue

            trig_log = pre_full["trig_log"][sp][delay:] if pre_full["trig_log"] is not None else None
            target_main = quantize_main_stick(pre_full["joy_x"][sp][delay:], pre_full["joy_y"][sp][delay:])
            target_cstick = quantize_cstick(pre_full["c_x"][sp][delay:], pre_full["c_y"][sp][delay:])
            target_buttons = encode_buttons(
                pre_full["btn_phys"][sp][delay:],
                pre_full["trig_l"][sp][delay:],
                pre_full["trig_r"][sp][delay:],
                trig_log,
            )

            trajectories.append(
                {
                    "cont": cont.astype(np.float16),
                    "self_action": self_action,
                    "opp_action": opp_action,
                    "stage_idx": stage_arr,
                    "target_main": target_main,
                    "target_cstick": target_cstick,
                    "target_buttons": target_buttons,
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
) -> Dict[str, Any]:
    """Download a batch of .slp files, parse into one compact .pt shard, and clean up raw files."""
    paths = resolve_project_paths(config, project_root)
    tmp_raw_dir = paths["tmp_raw_dir"]
    tmp_cache_dir = tmp_raw_dir / "_hf_cache"
    tmp_raw_dir.mkdir(parents=True, exist_ok=True)
    output_shard_path.parent.mkdir(parents=True, exist_ok=True)

    repo_id = config["hf_repo_id"]
    stage_maps = build_stage_maps(config["stages"])

    all_trajs: List[Dict[str, np.ndarray]] = []
    skip_counts: Counter[str] = Counter()
    parsed_replays = 0

    try:
        _clear_directory(tmp_raw_dir)
        tmp_cache_dir.mkdir(parents=True, exist_ok=True)

        iterator = tqdm(file_paths, desc=f"Ingest -> {output_shard_path.name}", disable=not show_progress)
        for rel_path in iterator:
            try:
                local_file = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=rel_path,
                        repo_type="dataset",
                        local_dir=str(tmp_raw_dir),
                        cache_dir=str(tmp_cache_dir),
                    )
                )
            except Exception as exc:
                skip_counts[f"download_error:{type(exc).__name__}"] += 1
                continue

            trajs, reason = parse_replay(local_file, config, stage_maps)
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
            "stage_idx": torch.from_numpy(np.concatenate([t["stage_idx"] for t in all_trajs], axis=0)),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a slice of manifest replays into a .pt shard.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.yaml")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    project_root = config_path.parent
    paths = resolve_project_paths(config, project_root)

    import json

    with open(paths["state_dir"] / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files = manifest["train_files"] if args.split == "train" else manifest["val_files"]
    batch_files = files[args.start_idx : args.start_idx + args.count]
    out_path = args.output if args.output.is_absolute() else (project_root / args.output)
    stats = ingest_batch(batch_files, out_path, config, project_root)
    print("Ingest stats:", stats)


if __name__ == "__main__":
    main()
