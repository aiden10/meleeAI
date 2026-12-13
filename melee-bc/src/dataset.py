"""Multi-shard PyTorch Dataset (MLP) and vectorized sequence store (GRU)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


def _load_concat_shards(shard_paths: Sequence[Path]) -> Tuple[Dict[str, torch.Tensor], List[Tuple[int, int]]]:
    if not shard_paths:
        raise ValueError("Requires at least one shard path.")

    cont_list: List[torch.Tensor] = []
    self_act_list: List[torch.Tensor] = []
    opp_act_list: List[torch.Tensor] = []
    stage_list: List[torch.Tensor] = []
    main_list: List[torch.Tensor] = []
    cstick_list: List[torch.Tensor] = []
    btn_list: List[torch.Tensor] = []
    replay_ranges: List[Tuple[int, int]] = []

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

        starts = shard["replay_starts"]
        for i in range(len(starts) - 1):
            r_start = offset + int(starts[i].item())
            r_end = offset + int(starts[i + 1].item())
            replay_ranges.append((r_start, r_end))
        offset += n_frames

    if not cont_list:
        raise ValueError("All provided shards are empty.")

    tensors = {
        "cont": torch.cat(cont_list, dim=0),
        "self_action": torch.cat(self_act_list, dim=0),
        "opp_action": torch.cat(opp_act_list, dim=0),
        "stage_idx": torch.cat(stage_list, dim=0),
        "target_main": torch.cat(main_list, dim=0),
        "target_cstick": torch.cat(cstick_list, dim=0),
        "target_buttons": torch.cat(btn_list, dim=0),
    }
    return tensors, replay_ranges


class MeleeShardDataset(Dataset):
    """Loads one or more compact .pt shards and exposes replay-boundary-safe K-frame windows."""

    def __init__(self, shard_paths: Sequence[Path], context_frames: int = 8) -> None:
        self.context_frames = int(context_frames)
        tensors, replay_ranges = _load_concat_shards(shard_paths)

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
        self.valid_indices = torch.cat(valid_parts, dim=0)
        self.replay_ranges = replay_ranges

    def __len__(self) -> int:
        return int(self.valid_indices.shape[0])

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        t = int(self.valid_indices[idx].item())
        s = t - self.context_frames + 1
        e = t + 1

        window = {
            "cont": self.cont[s:e].to(torch.float32),
            "self_action": self.self_action[s:e].to(torch.long),
            "opp_action": self.opp_action[s:e].to(torch.long),
            "stage_idx": self.stage_idx[s:e].to(torch.long),
        }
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
    """Vectorized contiguous shard store for replay-boundary-safe sequence-to-sequence GRU training."""

    def __init__(self, shard_paths: Sequence[Path], seq_len: int = 64) -> None:
        self.seq_len = int(seq_len)
        tensors, replay_ranges = _load_concat_shards(shard_paths)

        all_starts: List[torch.Tensor] = []
        non_overlap_starts: List[torch.Tensor] = []
        for r_start, r_end in replay_ranges:
            last_start = r_end - self.seq_len
            if last_start >= r_start:
                all_starts.append(torch.arange(r_start, last_start + 1, dtype=torch.int64))
                non_overlap_starts.append(torch.arange(r_start, last_start + 1, self.seq_len, dtype=torch.int64))

        if not all_starts:
            raise ValueError(f"No replays of length >= seq_len={self.seq_len} found.")

        self.cont = tensors["cont"]
        self.self_action = tensors["self_action"]
        self.opp_action = tensors["opp_action"]
        self.stage_idx = tensors["stage_idx"]
        self.target_main = tensors["target_main"]
        self.target_cstick = tensors["target_cstick"]
        self.target_buttons = tensors["target_buttons"]
        self.replay_ranges = replay_ranges
        self.all_valid_starts = torch.cat(all_starts, dim=0)
        self.non_overlapping_starts = torch.cat(non_overlap_starts, dim=0)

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
    """Yield vectorized (B, L, ...) sequence batches without Python per-item overhead."""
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
        idx = b_starts.unsqueeze(1) + seq_offsets  # (B, L)
        window = {
            "cont": store.cont[idx].to(torch.float32),
            "self_action": store.self_action[idx].to(torch.long),
            "opp_action": store.opp_action[idx].to(torch.long),
            "stage_idx": store.stage_idx[idx].to(torch.long),
        }
        targets = {
            "main": store.target_main[idx].to(torch.long),
            "cstick": store.target_cstick[idx].to(torch.long),
            "buttons": store.target_buttons[idx].to(torch.float32),
        }
        yield window, targets
