"""Multi-shard PyTorch Dataset with replay-boundary-safe K-frame windowing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


class MeleeShardDataset(Dataset):
    """Loads one or more compact .pt shards and exposes K-frame windows safely."""

    def __init__(self, shard_paths: Sequence[Path], context_frames: int = 8) -> None:
        if not shard_paths:
            raise ValueError("MeleeShardDataset requires at least one shard path.")
        self.context_frames = int(context_frames)

        cont_list: List[torch.Tensor] = []
        self_act_list: List[torch.Tensor] = []
        opp_act_list: List[torch.Tensor] = []
        stage_list: List[torch.Tensor] = []
        main_list: List[torch.Tensor] = []
        cstick_list: List[torch.Tensor] = []
        btn_list: List[torch.Tensor] = []
        valid_parts: List[torch.Tensor] = []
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
                first_valid = r_start + self.context_frames - 1
                if first_valid < r_end:
                    valid_parts.append(torch.arange(first_valid, r_end, dtype=torch.int64))

            offset += n_frames

        if not cont_list or not valid_parts:
            raise ValueError("No valid K-frame windows found across the provided shards.")

        self.cont = torch.cat(cont_list, dim=0)
        self.self_action = torch.cat(self_act_list, dim=0)
        self.opp_action = torch.cat(opp_act_list, dim=0)
        self.stage_idx = torch.cat(stage_list, dim=0)
        self.target_main = torch.cat(main_list, dim=0)
        self.target_cstick = torch.cat(cstick_list, dim=0)
        self.target_buttons = torch.cat(btn_list, dim=0)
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
