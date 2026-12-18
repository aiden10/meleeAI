"""Multi-shard PyTorch Dataset (MLP), vectorized sequence store, horizontal mirroring, and StatefulSequenceLoader (v2 GRU)."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.constants import (
    CONT_MIRROR_FLIP_INDICES,
    CONT_MIRROR_NEGATE_INDICES,
    CSTICK_MIRROR_MAP,
    OPP_CHAR_UNKNOWN,
)


def _load_concat_shards(
    shard_paths: Sequence[Path],
    default_self_char: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], List[Tuple[int, int]]]:
    if not shard_paths:
        raise ValueError("Requires at least one shard path.")

    cont_list: List[torch.Tensor] = []
    self_act_list: List[torch.Tensor] = []
    opp_act_list: List[torch.Tensor] = []
    self_char_list: List[torch.Tensor] = []
    opp_char_list: List[torch.Tensor] = []
    stage_list: List[torch.Tensor] = []
    prev_main_list: List[torch.Tensor] = []
    prev_cstick_list: List[torch.Tensor] = []
    prev_btn_list: List[torch.Tensor] = []
    main_list: List[torch.Tensor] = []
    cstick_list: List[torch.Tensor] = []
    btn_list: List[torch.Tensor] = []
    replay_ranges: List[Tuple[int, int]] = []

    has_self_char = True
    has_opp_char = True
    has_prev_action = True

    offset = 0
    for p in sorted(shard_paths):
        shard = torch.load(p, map_location="cpu", weights_only=True)
        n_frames = int(shard["cont"].shape[0])
        if n_frames == 0:
            continue

        cont_list.append(shard["cont"])
        self_act_list.append(shard["self_action"])
        opp_act_list.append(shard["opp_action"])
        stage_list.append(shard["stage_idx"])
        main_list.append(shard["target_main"])
        cstick_list.append(shard["target_cstick"])
        btn_list.append(shard["target_buttons"])

        if "self_char" in shard:
            self_char_list.append(shard["self_char"])
        elif default_self_char is not None:
            self_char_list.append(torch.full((n_frames,), int(default_self_char), dtype=torch.int8))
        else:
            has_self_char = False

        if "opp_char" in shard:
            opp_char_list.append(shard["opp_char"])
        else:
            has_opp_char = False

        if "prev_main" in shard and "prev_cstick" in shard and "prev_buttons" in shard:
            prev_main_list.append(shard["prev_main"])
            prev_cstick_list.append(shard["prev_cstick"])
            prev_btn_list.append(shard["prev_buttons"])
        else:
            has_prev_action = False

        starts = shard["replay_starts"]
        for i in range(len(starts) - 1):
            r_start = offset + int(starts[i].item())
            r_end = offset + int(starts[i + 1].item())
            replay_ranges.append((r_start, r_end))
        offset += n_frames

    if not cont_list:
        raise ValueError("All provided shards are empty.")

    tensors: Dict[str, torch.Tensor] = {
        "cont": torch.cat(cont_list, dim=0),
        "self_action": torch.cat(self_act_list, dim=0),
        "opp_action": torch.cat(opp_act_list, dim=0),
        "stage_idx": torch.cat(stage_list, dim=0),
        "target_main": torch.cat(main_list, dim=0),
        "target_cstick": torch.cat(cstick_list, dim=0),
        "target_buttons": torch.cat(btn_list, dim=0),
    }
    if has_self_char and self_char_list:
        tensors["self_char"] = torch.cat(self_char_list, dim=0)
    if has_opp_char and opp_char_list:
        tensors["opp_char"] = torch.cat(opp_char_list, dim=0)
    if has_prev_action and prev_main_list:
        tensors["prev_main"] = torch.cat(prev_main_list, dim=0)
        tensors["prev_cstick"] = torch.cat(prev_cstick_list, dim=0)
        tensors["prev_buttons"] = torch.cat(prev_btn_list, dim=0)
    return tensors, replay_ranges


def mirror_window_and_targets(
    window: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    main_mirror_map: torch.Tensor,
    slot_mask: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Apply exact horizontal mirror symmetry to selected batch slots (or entire batch if slot_mask is None).

    - Negates cont[..., [0, 6, 7, 14, 20]] (self_x, self_speed_air_x, self_speed_ground_x, rel_x, opp_speed_x).
    - Flips facing flags cont[..., [10, 22]] -> 1.0 - x.
    - Swaps C-stick 1 <-> 3 on target_cstick and prev_cstick (preserving 0, 2, 4, and MASK=5).
    - Remaps target_main and prev_main via main_mirror_map (preserving MASK=len(mirror_map)).
    """
    cont_d = int(window["cont"].shape[-1])
    neg_idx = [i for i in CONT_MIRROR_NEGATE_INDICES if i < cont_d]
    flip_idx = [i for i in CONT_MIRROR_FLIP_INDICES if i < cont_d]

    c_map = torch.as_tensor(CSTICK_MIRROR_MAP, dtype=torch.long, device=targets["cstick"].device)
    m_base = torch.as_tensor(main_mirror_map, dtype=torch.long, device=targets["main"].device)
    # Extend main mirror map by 1 entry so the [MASK] token maps to itself
    m_map = torch.cat([m_base, torch.tensor([len(m_base)], dtype=torch.long, device=m_base.device)])

    w_out = {k: v.clone() for k, v in window.items()}
    t_out = {k: v.clone() for k, v in targets.items()}

    if slot_mask is None:
        w_out["cont"][..., neg_idx] = -w_out["cont"][..., neg_idx]
        w_out["cont"][..., flip_idx] = 1.0 - w_out["cont"][..., flip_idx]
        t_out["main"] = m_map[t_out["main"]]
        t_out["cstick"] = c_map[t_out["cstick"]]
        if "prev_main" in w_out:
            w_out["prev_main"] = m_map[w_out["prev_main"]]
        if "prev_cstick" in w_out:
            w_out["prev_cstick"] = c_map[w_out["prev_cstick"]]
    else:
        sm = slot_mask.to(dtype=torch.bool, device=w_out["cont"].device)
        if bool(sm.any().item()):
            w_out["cont"][sm] = _mirror_cont_tensor(w_out["cont"][sm], neg_idx, flip_idx)
            t_out["main"][sm] = m_map[t_out["main"][sm]]
            t_out["cstick"][sm] = c_map[t_out["cstick"][sm]]
            if "prev_main" in w_out:
                w_out["prev_main"][sm] = m_map[w_out["prev_main"][sm]]
            if "prev_cstick" in w_out:
                w_out["prev_cstick"][sm] = c_map[w_out["prev_cstick"][sm]]

    return w_out, t_out


def _mirror_cont_tensor(cont_sub: torch.Tensor, neg_idx: List[int], flip_idx: List[int]) -> torch.Tensor:
    out = cont_sub.clone()
    out[..., neg_idx] = -out[..., neg_idx]
    out[..., flip_idx] = 1.0 - out[..., flip_idx]
    return out


class MeleeShardDataset(Dataset):
    """Loads one or more compact .pt shards and exposes replay-boundary-safe K-frame windows (MLP)."""

    def __init__(
        self,
        shard_paths: Sequence[Path],
        context_frames: int = 8,
        default_self_char: Optional[int] = None,
    ) -> None:
        self.context_frames = int(context_frames)
        tensors, replay_ranges = _load_concat_shards(shard_paths, default_self_char=default_self_char)

        valid_parts: List[torch.Tensor] = []
        for r_start, r_end in replay_ranges:
            first_valid = r_start + self.context_frames - 1
            if first_valid < r_end:
                valid_parts.append(torch.arange(first_valid, r_end, dtype=torch.int64))

        if not valid_parts:
            raise ValueError("No valid K-frame windows found across the provided shards.")

        self.cont = tensors["cont"]
        self.self_action = tensors["self_action"]
        self.opp_action = tensors["opp_action"]
        self.stage_idx = tensors["stage_idx"]
        self.target_main = tensors["target_main"]
        self.target_cstick = tensors["target_cstick"]
        self.target_buttons = tensors["target_buttons"]
        self.self_char = tensors.get("self_char")
        self.opp_char = tensors.get("opp_char")
        self.prev_main = tensors.get("prev_main")
        self.prev_cstick = tensors.get("prev_cstick")
        self.prev_buttons = tensors.get("prev_buttons")
        self.valid_indices = torch.cat(valid_parts, dim=0)
        self.replay_ranges = replay_ranges

    def __len__(self) -> int:
        return int(self.valid_indices.shape[0])

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        t = int(self.valid_indices[idx].item())
        s = t - self.context_frames + 1
        e = t + 1

        window: Dict[str, torch.Tensor] = {
            "cont": self.cont[s:e].to(torch.float32),
            "self_action": self.self_action[s:e].to(torch.long),
            "opp_action": self.opp_action[s:e].to(torch.long),
            "stage_idx": self.stage_idx[s:e].to(torch.long),
        }
        if self.self_char is not None:
            window["self_char"] = self.self_char[s:e].to(torch.long)
        if self.opp_char is not None:
            window["opp_char"] = self.opp_char[s:e].to(torch.long)
        if self.prev_main is not None and self.prev_cstick is not None and self.prev_buttons is not None:
            window["prev_main"] = self.prev_main[s:e].to(torch.long)
            window["prev_cstick"] = self.prev_cstick[s:e].to(torch.long)
            window["prev_buttons"] = self.prev_buttons[s:e].to(torch.float32)

        targets = {
            "main": self.target_main[t].to(torch.long),
            "cstick": self.target_cstick[t].to(torch.long),
            "buttons": self.target_buttons[t].to(torch.float32),
        }
        return window, targets


def create_dataloader(
    shard_paths: Sequence[Path],
    context_frames: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    dataset = MeleeShardDataset(shard_paths, context_frames=context_frames)
    effective_workers = 0 if os.name == "nt" else int(num_workers)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=effective_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


class MeleeSequenceStore:
    """Vectorized contiguous shard store supporting stateless chunks and stateful truncated BPTT."""

    def __init__(
        self,
        shard_paths: Sequence[Path],
        seq_len: int = 64,
        default_self_char: Optional[int] = None,
    ) -> None:
        self.seq_len = int(seq_len)
        tensors, replay_ranges = _load_concat_shards(shard_paths, default_self_char=default_self_char)

        all_starts: List[torch.Tensor] = []
        non_overlap_starts: List[torch.Tensor] = []
        valid_replays: List[Tuple[int, int]] = []
        for r_start, r_end in replay_ranges:
            if r_end > r_start:
                valid_replays.append((r_start, r_end))
            last_start = r_end - self.seq_len
            if last_start >= r_start:
                all_starts.append(torch.arange(r_start, last_start + 1, dtype=torch.int64))
                non_overlap_starts.append(torch.arange(r_start, last_start + 1, self.seq_len, dtype=torch.int64))

        if not valid_replays:
            raise ValueError("No valid replays found in provided shards.")

        self.cont = tensors["cont"]
        self.self_action = tensors["self_action"]
        self.opp_action = tensors["opp_action"]
        self.stage_idx = tensors["stage_idx"]
        self.target_main = tensors["target_main"]
        self.target_cstick = tensors["target_cstick"]
        self.target_buttons = tensors["target_buttons"]
        self.self_char = tensors.get("self_char")
        self.opp_char = tensors.get("opp_char")
        self.prev_main = tensors.get("prev_main")
        self.prev_cstick = tensors.get("prev_cstick")
        self.prev_buttons = tensors.get("prev_buttons")
        self.replay_ranges = valid_replays
        self.all_valid_starts = torch.cat(all_starts, dim=0) if all_starts else torch.empty(0, dtype=torch.int64)
        self.non_overlapping_starts = (
            torch.cat(non_overlap_starts, dim=0) if non_overlap_starts else torch.empty(0, dtype=torch.int64)
        )

    @property
    def total_frames(self) -> int:
        return int(self.cont.shape[0])

    @property
    def non_overlapping_frames(self) -> int:
        return int(self.non_overlapping_starts.shape[0]) * self.seq_len


def iter_sequence_batches(
    store: MeleeSequenceStore,
    batch_size: int,
    shuffle: bool,
    max_steps: Optional[int] = None,
    random_phase: bool = False,
) -> Iterator[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]]:
    """Yield vectorized (B, L, ...) stateless sequence batches."""
    if shuffle:
        if max_steps is not None:
            n_draw = int(max_steps) * int(batch_size)
            rand_idx = torch.randint(0, int(store.all_valid_starts.shape[0]), (n_draw,))
            starts = store.all_valid_starts[rand_idx]
        elif random_phase:
            parts: List[torch.Tensor] = []
            seq_len = store.seq_len
            for r_start, r_end in store.replay_ranges:
                max_last = r_end - seq_len
                if max_last < r_start:
                    continue
                max_off = min(seq_len - 1, max_last - r_start)
                off = int(torch.randint(0, max_off + 1, (1,)).item()) if max_off > 0 else 0
                parts.append(torch.arange(r_start + off, max_last + 1, seq_len, dtype=torch.int64))
            all_phase_starts = torch.cat(parts, dim=0)
            perm = torch.randperm(int(all_phase_starts.shape[0]))
            starts = all_phase_starts[perm]
        else:
            perm = torch.randperm(int(store.non_overlapping_starts.shape[0]))
            starts = store.non_overlapping_starts[perm]
    else:
        starts = store.non_overlapping_starts

    seq_offsets = torch.arange(store.seq_len, dtype=torch.int64).unsqueeze(0)
    n_total = int(starts.shape[0])
    for pos in range(0, n_total, int(batch_size)):
        b_starts = starts[pos : pos + int(batch_size)]
        idx = b_starts.unsqueeze(1) + seq_offsets
        window: Dict[str, torch.Tensor] = {
            "cont": store.cont[idx].to(torch.float32),
            "self_action": store.self_action[idx].to(torch.long),
            "opp_action": store.opp_action[idx].to(torch.long),
            "stage_idx": store.stage_idx[idx].to(torch.long),
        }
        if store.self_char is not None:
            window["self_char"] = store.self_char[idx].to(torch.long)
        if store.opp_char is not None:
            window["opp_char"] = store.opp_char[idx].to(torch.long)
        if store.prev_main is not None and store.prev_cstick is not None and store.prev_buttons is not None:
            window["prev_main"] = store.prev_main[idx].to(torch.long)
            window["prev_cstick"] = store.prev_cstick[idx].to(torch.long)
            window["prev_buttons"] = store.prev_buttons[idx].to(torch.float32)

        targets = {
            "main": store.target_main[idx].to(torch.long),
            "cstick": store.target_cstick[idx].to(torch.long),
            "buttons": store.target_buttons[idx].to(torch.float32),
        }
        yield window, targets


class StatefulSequenceLoader:
    """Streams B concurrent replays chronologically in seq_len chunks for Stateful Truncated BPTT.

    - Zeroes hidden state strictly per slot on replay start via `reset_mask (B,)`.
    - Masks out the first `burn_in_frames` after every replay start AND tail padding via `loss_mask (B, L)`.
    - Applies consistent per-replay horizontal mirroring (mirror_prob=0.5 during training).
    """

    def __init__(
        self,
        store: MeleeSequenceStore,
        batch_size: int = 64,
        seq_len: int = 128,
        burn_in_frames: int = 16,
        shuffle_replays: bool = True,
        mirror_prob: float = 0.0,
        main_mirror_map: Optional[np.ndarray] = None,
        mask_sd_frames: int = 0,
        seed: Optional[int] = None,
    ) -> None:
        self.store = store
        self.seq_len = int(seq_len)
        self.burn_in_frames = int(burn_in_frames)
        self.shuffle_replays = bool(shuffle_replays)
        self.mirror_prob = float(mirror_prob)
        self.main_mirror_map = (
            torch.as_tensor(main_mirror_map, dtype=torch.long) if main_mirror_map is not None else None
        )
        self.mask_sd_frames = int(mask_sd_frames)
        self.sd_exclude_mask: Optional[torch.Tensor] = (
            self._build_sd_exclude_mask(store, self.mask_sd_frames) if self.mask_sd_frames > 0 else None
        )
        self.rng = random.Random(seed)
        self.batch_size = min(int(batch_size), len(store.replay_ranges))
        if self.batch_size <= 0:
            raise ValueError("StatefulSequenceLoader requires at least 1 replay.")

    @staticmethod
    def _build_sd_exclude_mask(store: MeleeSequenceStore, window_frames: int) -> torch.Tensor:
        """Mark frames preceding human self-destructs (stock drop at <45% with no recent damage) for loss masking."""
        n = store.total_frames
        excl = torch.zeros(n, dtype=torch.bool)
        pct = store.cont[:, 2].float()
        stocks = store.cont[:, 3].float()
        dmg_win = 180
        for r_s, r_e in store.replay_ranges:
            if r_e - r_s < 4:
                continue
            s_slice = stocks[r_s:r_e]
            p_slice = pct[r_s:r_e]
            drops = torch.nonzero(s_slice[1:] < s_slice[:-1] - 0.05, as_tuple=False).squeeze(-1) + 1
            for d_rel in drops.tolist():
                if float(p_slice[d_rel - 1].item()) >= 0.45:
                    continue
                lo_dmg = max(0, d_rel - dmg_win)
                # Check if percent increased meaningfully before the stock loss
                p_win = p_slice[lo_dmg:d_rel]
                took_hit = bool((p_win[1:] > p_win[:-1] + 0.015).any().item()) if len(p_win) > 1 else False
                if not took_hit:
                    lo = r_s + max(0, d_rel - window_frames)
                    hi = r_s + d_rel + 1
                    excl[lo:hi] = True
        return excl

    def estimate_steps(self) -> int:
        total_chunks = sum(
            (r_end - r_start + self.seq_len - 1) // self.seq_len for r_start, r_end in self.store.replay_ranges
        )
        return max(1, (total_chunks + self.batch_size - 1) // self.batch_size)

    def __iter__(
        self,
    ) -> Iterator[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]]:
        replays = list(self.store.replay_ranges)
        if self.shuffle_replays:
            self.rng.shuffle(replays)

        B = self.batch_size
        L = self.seq_len
        cont_dim = int(self.store.cont.shape[1])
        has_self_char = self.store.self_char is not None
        has_opp_char = self.store.opp_char is not None
        has_prev = (
            self.store.prev_main is not None
            and self.store.prev_cstick is not None
            and self.store.prev_buttons is not None
        )

        queue_idx = 0
        slot_pos = [0] * B
        slot_end = [0] * B
        slot_age = [0] * B
        slot_active = [False] * B
        slot_reset = [True] * B
        slot_mirror = [False] * B

        def _load_slot(i: int) -> None:
            nonlocal queue_idx
            if queue_idx < len(replays):
                r_s, r_e = replays[queue_idx]
                queue_idx += 1
                slot_pos[i] = r_s
                slot_end[i] = r_e
                slot_age[i] = 0
                slot_active[i] = True
                slot_reset[i] = True
                slot_mirror[i] = (self.mirror_prob > 0.0) and (self.rng.random() < self.mirror_prob)
            else:
                slot_active[i] = False
                slot_reset[i] = True
                slot_mirror[i] = False

        for i in range(B):
            _load_slot(i)

        while any(slot_active):
            cont = torch.zeros((B, L, cont_dim), dtype=torch.float32)
            self_act = torch.zeros((B, L), dtype=torch.long)
            opp_act = torch.zeros((B, L), dtype=torch.long)
            stage_idx = torch.zeros((B, L), dtype=torch.long)
            self_char = torch.full((B, L), OPP_CHAR_UNKNOWN, dtype=torch.long) if has_self_char else None
            opp_char = torch.full((B, L), OPP_CHAR_UNKNOWN, dtype=torch.long) if has_opp_char else None
            prev_main = torch.zeros((B, L), dtype=torch.long) if has_prev else None
            prev_cstick = torch.zeros((B, L), dtype=torch.long) if has_prev else None
            prev_buttons = torch.zeros((B, L, 5), dtype=torch.float32) if has_prev else None

            tgt_main = torch.zeros((B, L), dtype=torch.long)
            tgt_cstick = torch.zeros((B, L), dtype=torch.long)
            tgt_buttons = torch.zeros((B, L, 5), dtype=torch.float32)

            reset_mask = torch.zeros((B,), dtype=torch.bool)
            loss_mask = torch.zeros((B, L), dtype=torch.bool)
            mirror_mask = torch.zeros((B,), dtype=torch.bool)

            for i in range(B):
                if not slot_active[i]:
                    reset_mask[i] = True
                    continue

                reset_mask[i] = slot_reset[i]
                slot_reset[i] = False
                mirror_mask[i] = slot_mirror[i]

                s = slot_pos[i]
                avail = min(L, slot_end[i] - s)
                e = s + avail

                cont[i, :avail] = self.store.cont[s:e].to(torch.float32)
                self_act[i, :avail] = self.store.self_action[s:e].to(torch.long)
                opp_act[i, :avail] = self.store.opp_action[s:e].to(torch.long)
                stage_idx[i, :avail] = self.store.stage_idx[s:e].to(torch.long)
                if self_char is not None and self.store.self_char is not None:
                    self_char[i, :avail] = self.store.self_char[s:e].to(torch.long)
                if opp_char is not None and self.store.opp_char is not None:
                    opp_char[i, :avail] = self.store.opp_char[s:e].to(torch.long)
                if (
                    prev_main is not None
                    and prev_cstick is not None
                    and prev_buttons is not None
                    and self.store.prev_main is not None
                    and self.store.prev_cstick is not None
                    and self.store.prev_buttons is not None
                ):
                    prev_main[i, :avail] = self.store.prev_main[s:e].to(torch.long)
                    prev_cstick[i, :avail] = self.store.prev_cstick[s:e].to(torch.long)
                    prev_buttons[i, :avail] = self.store.prev_buttons[s:e].to(torch.float32)

                tgt_main[i, :avail] = self.store.target_main[s:e].to(torch.long)
                tgt_cstick[i, :avail] = self.store.target_cstick[s:e].to(torch.long)
                tgt_buttons[i, :avail] = self.store.target_buttons[s:e].to(torch.float32)

                age0 = slot_age[i]
                valid_start_t = max(0, self.burn_in_frames - age0)
                if valid_start_t < avail:
                    loss_mask[i, valid_start_t:avail] = True
                    if self.sd_exclude_mask is not None:
                        loss_mask[i, valid_start_t:avail] &= ~self.sd_exclude_mask[s + valid_start_t : e]

                slot_pos[i] = e
                slot_age[i] = age0 + avail
                if slot_pos[i] >= slot_end[i]:
                    _load_slot(i)

            window: Dict[str, torch.Tensor] = {
                "cont": cont,
                "self_action": self_act,
                "opp_action": opp_act,
                "stage_idx": stage_idx,
            }
            if self_char is not None:
                window["self_char"] = self_char
            if opp_char is not None:
                window["opp_char"] = opp_char
            if prev_main is not None and prev_cstick is not None and prev_buttons is not None:
                window["prev_main"] = prev_main
                window["prev_cstick"] = prev_cstick
                window["prev_buttons"] = prev_buttons

            targets = {
                "main": tgt_main,
                "cstick": tgt_cstick,
                "buttons": tgt_buttons,
            }

            if self.mirror_prob > 0.0 and self.main_mirror_map is not None and bool(mirror_mask.any().item()):
                window, targets = mirror_window_and_targets(
                    window, targets, self.main_mirror_map, slot_mask=mirror_mask
                )

            yield window, targets, reset_mask, loss_mask
