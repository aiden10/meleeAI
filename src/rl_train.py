"""Recurrent PPO RL training (Curriculum mode & 4-Way League: Self-Play + Slippi-AI + SmashBot + Lv.9 CPU)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import multiprocessing
import os
import random
import shutil
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.rl_env import collect_episode_worker
from src.rl_model import (
    MeleeActorCritic,
    compute_exact_bc_kl,
    forward_bc_reference_logits,
    load_actor_critic_from_bc,
    save_rl_checkpoint,
)
from src.slippi_ai_adapter import resolve_slippi_ai_model

RL_METRICS_HEADER = [
    "step",
    "episode",
    "update",
    "cpu_level",
    "reward",
    "win_rate",
    "stocks_taken",
    "stocks_lost",
    "damage_dealt",
    "damage_taken",
    "self_destructs",
    "air_dodges_per_min",
    "avg_match_frames",
    "avg_speed_x",
    "policy_loss",
    "value_loss",
    "entropy",
    "kl_div",
    "bc_kl",
    "elapsed_sec",
]

RL_LEAGUE_METRICS_HEADER = RL_METRICS_HEADER + [
    "offstage_ad_per_min",
    "sp_win_rate",
    "sp_stocks_taken",
    "sp_sd",
    "sai_win_rate",
    "sai_stocks_taken",
    "sai_sd",
    "sb_win_rate",
    "sb_stocks_taken",
    "sb_sd",
    "cpu_win_rate",
    "cpu_stocks_taken",
    "cpu_sd",
    "recoveries",
    "pool_size",
    "sb_errors",
    "sai_errors",
    "league_stage",
]

CURRICULUM_LEVELS = (3, 5, 7, 9)
DEFAULT_STAGES = ("BATTLEFIELD", "FINAL_DESTINATION", "YOSHIS_STORY", "DREAM_LAND_64", "POKEMON_STADIUM")
DEFAULT_OPPONENTS = ("MARTH", "FOX", "FALCO", "CPTFALCON", "PEACH")
DEFAULT_SLIPPI_AI_CHARS = ("GANONDORF", "FOX", "MARTH", "FALCO")

# Staged League RL curriculum: prevents fresh BC collapse by ramping difficulty cleanly across 3 stages.
LEAGUE_STAGES: Tuple[Dict[str, Any], ...] = (
    {
        "stage_num": 1,
        "name": "Stabilize",
        "mix": (4, 0, 2, 2),
        "cpu_level": 7,
        "smashbot_difficulty": 2,
        "sai_chars": (),
        "min_win": 0.60,
        "max_sd": 1.20,
        "max_updates": 40,
    },
    {
        "stage_num": 2,
        "name": "Imitation",
        "mix": (2, 2, 2, 2),
        "cpu_level": 9,
        "smashbot_difficulty": 3,
        "sai_chars": ("MARTH", "FALCO", "FOX"),
        "min_win": 0.50,
        "max_sd": 1.20,
        "max_updates": 50,
    },
    {
        "stage_num": 3,
        "name": "Boss",
        "mix": (2, 3, 2, 1),
        "cpu_level": 9,
        "smashbot_difficulty": 4,
        "sai_chars": ("MARTH", "FALCO", "FOX"),
        "min_win": 1.01,
        "max_sd": 0.0,
        "max_updates": 9999,
    },
)


class SelfPlayPool:
    """Prioritized Fictitious Self-Play (PFSP) opponent checkpoint pool persisted in state/rl_pool.json."""

    def __init__(self, pool_dir: Path, state_path: Path, max_size: int = 12) -> None:
        self.pool_dir = pool_dir
        self.state_path = state_path
        self.max_size = int(max_size)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict[str, Any]] = []
        self.next_id = 0
        if self.state_path.is_file():
            self._load()

    def _load(self) -> None:
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.next_id = int(data.get("next_id", 0))
        valid: List[Dict[str, Any]] = []
        for e in data.get("entries", []):
            p = Path(e["path"])
            if p.is_file():
                valid.append(e)
        self.entries = valid

    def save(self) -> None:
        payload = {"next_id": self.next_id, "entries": self.entries}
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def ensure_seed(self, label: str, src_ckpt: Path, anchor: bool = True) -> None:
        if any(e.get("label") == label for e in self.entries):
            return
        pool_id = f"pool_{self.next_id:03d}_{label}"
        self.next_id += 1
        dst = self.pool_dir / f"{pool_id}.pt"
        shutil.copy2(src_ckpt, dst)
        self.entries.append(
            {
                "id": pool_id,
                "label": label,
                "path": str(dst.resolve()),
                "ema_win": 0.5,
                "games": 0,
                "anchor": bool(anchor),
            }
        )
        self.save()

    def add_snapshot(self, update: int, ac: MeleeActorCritic, config: Dict[str, Any]) -> str:
        pool_id = f"pool_{self.next_id:03d}_upd{update:03d}"
        self.next_id += 1
        dst = self.pool_dir / f"{pool_id}.pt"
        save_rl_checkpoint(dst, ac, optimizer=None, config=config, extra={"update": update})
        self.entries.append(
            {
                "id": pool_id,
                "label": f"upd{update:03d}",
                "path": str(dst.resolve()),
                "ema_win": 0.5,
                "games": 0,
                "anchor": False,
            }
        )
        while len(self.entries) > self.max_size:
            candidates = [i for i, e in enumerate(self.entries) if not e.get("anchor", False)]
            if not candidates:
                break
            drop_i = max(candidates, key=lambda i: (self.entries[i]["ema_win"], -i))
            dropped = self.entries.pop(drop_i)
            try:
                Path(dropped["path"]).unlink(missing_ok=True)
            except Exception:
                pass
        self.save()
        return pool_id

    def sample(self, latest_weights: Path, latest_prob: float = 0.40) -> Tuple[str, Path]:
        if not self.entries or random.random() < latest_prob:
            return "self_latest", latest_weights
        weights = [(1.0 - float(e["ema_win"])) ** 2 + 0.05 for e in self.entries]
        chosen = random.choices(self.entries, weights=weights, k=1)[0]
        return str(chosen["id"]), Path(chosen["path"])

    def record_result(self, pool_id: Optional[str], won: int) -> None:
        if not pool_id or pool_id == "self_latest":
            return
        for e in self.entries:
            if e["id"] == pool_id:
                e["games"] = int(e.get("games", 0)) + 1
                g = e["games"]
                alpha = 0.25 if g > 4 else (1.0 / g)
                e["ema_win"] = round((1.0 - alpha) * float(e["ema_win"]) + alpha * float(won), 4)
                break


def _interleave_league_types(n_sp: int, n_sai: int, n_sb: int, n_cpu: int) -> List[str]:
    """Spread all 4 opponent types evenly across parallel worker waves."""
    counts = {"selfplay": int(n_sp), "slippi_ai": int(n_sai), "smashbot": int(n_sb), "cpu": int(n_cpu)}
    order = ["selfplay", "slippi_ai", "smashbot", "cpu"]
    result: List[str] = []
    while sum(counts.values()) > 0:
        for k in order:
            if counts[k] > 0:
                result.append(k)
                counts[k] -= 1
    return result


def _refresh_dashboard(project_root: Path) -> None:
    try:
        import importlib
        import visualize

        importlib.reload(visualize)
        visualize.build_dashboard(project_root / "state", project_root / "dashboard.html")
    except Exception:
        pass


def _collate_chunks(chunks: List[Dict[str, np.ndarray]], indices: List[int], device: torch.device) -> Dict[str, Any]:
    sel = [chunks[i] for i in indices]
    obs = {
        "cont": torch.from_numpy(np.stack([c["cont"] for c in sel], axis=0)).to(device=device, dtype=torch.float32),
        "self_action": torch.from_numpy(np.stack([c["self_action"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "opp_action": torch.from_numpy(np.stack([c["opp_action"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "stage_idx": torch.from_numpy(np.stack([c["stage_idx"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "opp_char": torch.from_numpy(np.stack([c["opp_char"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "self_char": torch.from_numpy(np.stack([c["self_char"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "prev_main": torch.from_numpy(np.stack([c["prev_main"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "prev_cstick": torch.from_numpy(np.stack([c["prev_cstick"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "prev_buttons": torch.from_numpy(np.stack([c["prev_buttons"] for c in sel], axis=0)).to(device=device, dtype=torch.float32),
    }
    if "proj" in sel[0]:
        obs["proj"] = torch.from_numpy(np.stack([c["proj"] for c in sel], axis=0)).to(device=device, dtype=torch.float32)
    actions = {
        "btn_combo": torch.from_numpy(np.stack([c["act_btn_combo"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "btn_vec": torch.from_numpy(np.stack([c["act_btn_vec"] for c in sel], axis=0)).to(device=device, dtype=torch.float32),
        "main": torch.from_numpy(np.stack([c["act_main"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "cstick": torch.from_numpy(np.stack([c["act_cstick"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
    }
    hx_init = torch.from_numpy(np.stack([c["hx_init"] for c in sel], axis=1)).to(device=device, dtype=torch.float32)
    ref_hx_init = torch.from_numpy(np.stack([c["ref_hx_init"] for c in sel], axis=1)).to(device=device, dtype=torch.float32)
    return {
        "obs": obs,
        "actions": actions,
        "hx_init": hx_init,
        "ref_hx_init": ref_hx_init,
        "old_logp": torch.from_numpy(np.stack([c["old_logp"] for c in sel], axis=0)).to(device=device, dtype=torch.float32),
        "old_values": torch.from_numpy(np.stack([c["old_values"] for c in sel], axis=0)).to(device=device, dtype=torch.float32),
        "advantages": torch.from_numpy(np.stack([c["advantages"] for c in sel], axis=0)).to(device=device, dtype=torch.float32),
        "returns": torch.from_numpy(np.stack([c["returns"] for c in sel], axis=0)).to(device=device, dtype=torch.float32),
        "valid_mask": torch.from_numpy(np.stack([c["valid_mask"] for c in sel], axis=0)).to(device=device, dtype=torch.bool),
    }


def ppo_update(
    ac: MeleeActorCritic,
    ref_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    chunks: List[Dict[str, np.ndarray]],
    device: torch.device,
    value_only: bool = False,
    ppo_epochs: int = 3,
    minibatch_chunks: int = 32,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.002,
    kl_coef: float = 0.08,
    target_kl: float = 0.05,
    max_grad_norm: float = 0.5,
    temperature: float = 1.0,
) -> Dict[str, float]:
    """Run Recurrent PPO mini-batch updates with deterministic actor eval() mode (no dropout ratio corruption)."""
    ac.actor.eval()
    ac.value_head.train()

    for p in ac.actor.parameters():
        p.requires_grad_(not value_only)
    for p in ac.value_head.parameters():
        p.requires_grad_(True)

    all_adv = np.concatenate([c["advantages"][c["valid_mask"]] for c in chunks])
    adv_mean = float(all_adv.mean()) if len(all_adv) > 0 else 0.0
    adv_std = float(all_adv.std()) + 1e-8 if len(all_adv) > 0 else 1.0

    n_chunks = len(chunks)
    sum_pi = 0.0
    sum_vf = 0.0
    sum_ent = 0.0
    sum_approx_kl = 0.0
    sum_bc_kl = 0.0
    n_steps = 0

    for ep in range(int(ppo_epochs)):
        perm = list(range(n_chunks))
        random.shuffle(perm)
        ep_kl_vals: List[float] = []

        for s in range(0, n_chunks, int(minibatch_chunks)):
            mb_idx = perm[s : s + int(minibatch_chunks)]
            mb = _collate_chunks(chunks, mb_idx, device)
            mask = mb["valid_mask"]
            if not bool(mask.any().item()):
                continue

            adv = (mb["advantages"] - adv_mean) / adv_std
            new_logp, entropy, values, actor_logits = ac.evaluate_chunks(
                mb["obs"], mb["actions"], mb["hx_init"], temperature=temperature
            )

            m_f = mask.to(dtype=torch.float32)
            m_sum = m_f.sum().clamp_min(1.0)

            v_pred = values
            v_clipped = mb["old_values"] + (v_pred - mb["old_values"]).clamp(-clip_eps, clip_eps)
            vf_loss_1 = (v_pred - mb["returns"]).pow(2)
            vf_loss_2 = (v_clipped - mb["returns"]).pow(2)
            vf_loss = 0.5 * (torch.maximum(vf_loss_1, vf_loss_2) * m_f).sum() / m_sum

            if value_only:
                loss = vf_loss
                pi_loss_val = 0.0
                ent_val = float((entropy * m_f).sum().item() / m_sum.item())
                approx_kl_val = 0.0
                bc_kl_val = 0.0
            else:
                log_ratio = (new_logp - mb["old_logp"]).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                surr1 = ratio * adv
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
                pi_loss = -(torch.minimum(surr1, surr2) * m_f).sum() / m_sum

                ent_mean = (entropy * m_f).sum() / m_sum

                ref_logits = forward_bc_reference_logits(
                    ref_model, mb["obs"], mb["actions"]["btn_vec"], mb["ref_hx_init"], temperature=temperature
                )
                bc_kl_per_frame = compute_exact_bc_kl(actor_logits, ref_logits, ac.categorical_buttons)
                bc_kl_mean = (bc_kl_per_frame * m_f).sum() / m_sum

                loss = pi_loss + vf_coef * vf_loss + kl_coef * bc_kl_mean - ent_coef * ent_mean

                with torch.no_grad():
                    approx_kl = (((ratio - 1.0) - log_ratio) * m_f).sum() / m_sum
                    approx_kl_val = float(approx_kl.item())
                    ep_kl_vals.append(approx_kl_val)
                pi_loss_val = float(pi_loss.item())
                ent_val = float(ent_mean.item())
                bc_kl_val = float(bc_kl_mean.item())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ac.parameters(), max_norm=max_grad_norm)
            optimizer.step()

            sum_pi += pi_loss_val
            sum_vf += float(vf_loss.item())
            sum_ent += ent_val
            sum_approx_kl += approx_kl_val
            sum_bc_kl += bc_kl_val
            n_steps += 1

        if not value_only and ep_kl_vals and (sum(ep_kl_vals) / len(ep_kl_vals)) > target_kl:
            break

    for p in ac.actor.parameters():
        p.requires_grad_(True)

    d = max(n_steps, 1)
    return {
        "policy_loss": sum_pi / d,
        "value_loss": sum_vf / d,
        "entropy": sum_ent / d,
        "kl_div": sum_approx_kl / d,
        "bc_kl": sum_bc_kl / d,
    }


def _subset_avg(stats_list: List[Dict[str, Any]], opp_type: str, key: str) -> Optional[float]:
    sub = [s[key] for s in stats_list if s.get("opponent_type") == opp_type and key in s]
    if not sub:
        return None
    return float(sum(sub) / len(sub))


def run_rl_training(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root).resolve()
    ckpt_dir = project_root / "checkpoints"
    state_dir = project_root / "state"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    is_league = str(args.mode).lower() == "league"
    device = torch.device("cpu")

    bc_anchor_path = args.bc_checkpoint if args.bc_checkpoint.is_absolute() else (project_root / args.bc_checkpoint)
    if not bc_anchor_path.is_file():
        raise FileNotFoundError(f"BC anchor checkpoint not found: {bc_anchor_path}")

    ac, ref_model, config = load_actor_critic_from_bc(bc_anchor_path, device=device)
    target_char = str(config["target_character"]).upper()

    init_rl_path: Optional[Path] = None
    if args.init_rl is not None:
        init_rl_path = args.init_rl if args.init_rl.is_absolute() else (project_root / args.init_rl)
        if not init_rl_path.is_file():
            raise FileNotFoundError(f"Init RL checkpoint not found: {init_rl_path}")
        i_ckpt = torch.load(init_rl_path, map_location=device, weights_only=False)
        ac.actor.load_state_dict(i_ckpt["model_state_dict"])
        if "value_head_state_dict" in i_ckpt:
            ac.value_head.load_state_dict(i_ckpt["value_head_state_dict"])
        print(f"Initialized trainable Actor+Critic from {init_rl_path.name} (BC KL anchor: {bc_anchor_path.name})")

    optimizer = torch.optim.AdamW(
        [
            {"params": ac.actor.parameters(), "lr": float(args.actor_lr), "weight_decay": 1e-4},
            {"params": ac.value_head.parameters(), "lr": float(args.critic_lr), "weight_decay": 1e-4},
        ]
    )

    start_update = 1
    total_frames = 0
    total_episodes = 0
    curriculum_idx = 0
    if args.start_cpu_level in CURRICULUM_LEVELS:
        curriculum_idx = CURRICULUM_LEVELS.index(args.start_cpu_level)
    staged_league = bool(is_league and args.staged_league)
    league_stage_idx = max(0, min(len(LEAGUE_STAGES) - 1, int(args.start_league_stage) - 1))
    stage_updates = 0
    best_score = -1e9

    if is_league:
        rl_latest = ckpt_dir / "rl_league_latest.pt"
        rl_best = ckpt_dir / "rl_league_best.pt"
        rollout_weights = ckpt_dir / "_rl_league_rollout.pt"
        ref_weights_file = ckpt_dir / "_rl_league_bc_anchor.pt"
        csv_path = state_dir / "rl_league_metrics.csv"
        csv_header = RL_LEAGUE_METRICS_HEADER
    else:
        rl_latest = ckpt_dir / "rl_latest.pt"
        rl_best = ckpt_dir / "rl_best.pt"
        rollout_weights = ckpt_dir / "_rl_rollout_weights.pt"
        ref_weights_file = ckpt_dir / "_rl_bc_anchor.pt"
        csv_path = state_dir / "rl_metrics.csv"
        csv_header = RL_METRICS_HEADER

    shutil.copy2(bc_anchor_path, ref_weights_file)

    if args.resume_rl is not None:
        res_p = args.resume_rl if args.resume_rl.is_absolute() else (project_root / args.resume_rl)
        if res_p.is_file():
            r_ckpt = torch.load(res_p, map_location=device, weights_only=False)
            ac.actor.load_state_dict(r_ckpt["model_state_dict"])
            if "value_head_state_dict" in r_ckpt:
                ac.value_head.load_state_dict(r_ckpt["value_head_state_dict"])
            if "optimizer_state_dict" in r_ckpt:
                optimizer.load_state_dict(r_ckpt["optimizer_state_dict"])
                # Re-apply CLI learning rates so resume overrides saved checkpoint LR
                optimizer.param_groups[0]["lr"] = float(args.actor_lr)
                optimizer.param_groups[1]["lr"] = float(args.critic_lr)
            start_update = int(r_ckpt.get("update", 0)) + 1
            total_frames = int(r_ckpt.get("total_frames", 0))
            total_episodes = int(r_ckpt.get("total_episodes", 0))
            curriculum_idx = int(r_ckpt.get("curriculum_idx", curriculum_idx))
            league_stage_idx = int(r_ckpt.get("league_stage_idx", league_stage_idx))
            stage_updates = int(r_ckpt.get("stage_updates", stage_updates))
            best_score = float(r_ckpt.get("best_score", best_score))
            print(
                f"Resumed RL ({args.mode}) from {res_p.name}: update={start_update}, frames={total_frames:,}, "
                f"episodes={total_episodes}, cpu_level={CURRICULUM_LEVELS[curriculum_idx]}, "
                f"league_stage={league_stage_idx + 1 if staged_league else 0}, best_score={best_score:.3f}"
            )

    sp_pool: Optional[SelfPlayPool] = None
    smashbot_dir = args.smashbot_dir if args.smashbot_dir.is_absolute() else (project_root / args.smashbot_dir)
    slippi_ai_repo = args.slippi_ai_repo if args.slippi_ai_repo.is_absolute() else (project_root / args.slippi_ai_repo)
    slippi_ai_models_dir = (
        args.slippi_ai_models_dir
        if args.slippi_ai_models_dir.is_absolute()
        else (project_root / args.slippi_ai_models_dir)
    )
    slippi_ai_chars = list(args.slippi_ai_chars) if args.slippi_ai_chars else list(DEFAULT_SLIPPI_AI_CHARS)

    league_schedule: List[str] = []
    if is_league:
        if staged_league:
            # Verify all Stage 1-3 assets up front so stage advancement never fails mid-run
            if not (smashbot_dir / "esagent.py").is_file():
                raise FileNotFoundError(f"SmashBot not found at {smashbot_dir}")
            for ch in DEFAULT_SLIPPI_AI_CHARS:
                resolve_slippi_ai_model(slippi_ai_models_dir, ch)
            st_cfg = LEAGUE_STAGES[league_stage_idx]
            n_sp, n_sai, n_sb, n_cpu = st_cfg["mix"]
            league_schedule = _interleave_league_types(n_sp, n_sai, n_sb, n_cpu)
        else:
            if len(args.league_mix) == 3:
                n_sp, n_sb, n_cpu = [int(x) for x in args.league_mix]
                n_sai = 0
            elif len(args.league_mix) == 4:
                n_sp, n_sai, n_sb, n_cpu = [int(x) for x in args.league_mix]
            else:
                raise ValueError("--league-mix expects 4 ints: SP SAI SB CPU (or legacy 3 ints: SP SB CPU)")
            league_schedule = _interleave_league_types(n_sp, n_sai, n_sb, n_cpu)
            if not league_schedule:
                raise ValueError("--league-mix must sum to >= 1")
            if n_sb > 0 and not (smashbot_dir / "esagent.py").is_file():
                raise FileNotFoundError(f"SmashBot not found at {smashbot_dir}")
            if n_sai > 0:
                for ch in slippi_ai_chars:
                    resolve_slippi_ai_model(slippi_ai_models_dir, ch)
        sp_pool = SelfPlayPool(
            pool_dir=ckpt_dir / "rl_pool",
            state_path=state_dir / "rl_pool.json",
            max_size=int(args.pool_max_size),
        )
        sp_pool.ensure_seed("bc_ft", bc_anchor_path, anchor=True)
        if init_rl_path is not None:
            sp_pool.ensure_seed("rl_init", init_rl_path, anchor=True)
        for seed_p in (args.seed_pool or []):
            sp_path = seed_p if seed_p.is_absolute() else (project_root / seed_p)
            if sp_path.is_file():
                sp_pool.ensure_seed(sp_path.stem, sp_path, anchor=True)

    write_header = not csv_path.exists()
    rolling_wins: Deque[int] = deque(maxlen=16)
    rolling_sds: Deque[int] = deque(maxlen=16)
    rolling_scores: Deque[float] = deque(maxlen=24 if is_league else 16)

    mp_ctx = multiprocessing.get_context("spawn")
    stages = list(args.stages) if args.stages else list(DEFAULT_STAGES)
    opponents = list(args.opponents) if args.opponents else list(DEFAULT_OPPONENTS)
    eps_per_update = len(league_schedule) if is_league else int(args.episodes_per_update)

    if is_league:
        stage_desc = (
            f"STAGED(S{league_stage_idx + 1}:{LEAGUE_STAGES[league_stage_idx]['name']})"
            if staged_league
            else "FIXED"
        )
        print(
            f"RL 4-WAY LEAGUE PPO [{stage_desc}] starting: updates={start_update}..{start_update + args.num_updates - 1}, "
            f"workers={args.num_workers}, mix(SP/SAI/SB/CPU)=({n_sp},{n_sai},{n_sb},{n_cpu}), "
            f"cpu_level={LEAGUE_STAGES[league_stage_idx]['cpu_level'] if staged_league else CURRICULUM_LEVELS[curriculum_idx]}, "
            f"sb_diff={LEAGUE_STAGES[league_stage_idx]['smashbot_difficulty'] if staged_league else args.smashbot_difficulty}, "
            f"kl_coef={args.kl_coef}, ent_coef={args.ent_coef}, offstage_ad_pen={args.offstage_ad_penalty}, "
            f"stall={args.stall_penalty}@{args.stall_grace_frames}f, rec_bonus={args.recovery_bonus}, "
            f"actor_lr={args.actor_lr:.1e}, critic_lr={args.critic_lr:.1e}, "
            f"value_warmup={args.value_warmup_updates}, pool_size={len(sp_pool.entries) if sp_pool else 0}"
        )
    else:
        print(
            f"RL PPO starting from {bc_anchor_path.name}: updates={start_update}..{start_update + args.num_updates - 1}, "
            f"workers={args.num_workers}, eps/update={eps_per_update}, "
            f"cpu_level={CURRICULUM_LEVELS[curriculum_idx]}, kl_coef={args.kl_coef}, "
            f"actor_lr={args.actor_lr:.1e}, critic_lr={args.critic_lr:.1e}, "
            f"value_warmup={args.value_warmup_updates}"
        )

    sai_counter = total_episodes
    for update in range(start_update, start_update + int(args.num_updates)):
        up_t0 = time.monotonic()
        if staged_league:
            st_cfg = LEAGUE_STAGES[league_stage_idx]
            cur_schedule = _interleave_league_types(*st_cfg["mix"])
            cpu_level = int(st_cfg["cpu_level"])
            cur_sb_diff = int(st_cfg["smashbot_difficulty"])
            cur_sai_chars = list(st_cfg["sai_chars"])
            cur_eps = len(cur_schedule)
        else:
            cur_schedule = league_schedule
            cpu_level = CURRICULUM_LEVELS[curriculum_idx]
            cur_sb_diff = int(args.smashbot_difficulty)
            cur_sai_chars = slippi_ai_chars
            cur_eps = eps_per_update
        value_only = update <= int(args.value_warmup_updates)

        save_rl_checkpoint(rollout_weights, ac, optimizer=None, config=config)

        tasks: List[Dict[str, Any]] = []
        for ep_i in range(cur_eps):
            g_ep = total_episodes + ep_i
            stage_name = stages[g_ep % len(stages)]
            opp_type = cur_schedule[ep_i] if is_league else "cpu"

            task: Dict[str, Any] = {
                "weights_path": str(rollout_weights),
                "ref_weights_path": str(ref_weights_file),
                "iso_path": str(args.iso_path),
                "dolphin_path": str(args.dolphin_path),
                "stage": stage_name,
                "opponent_type": opp_type,
                "opponent_char": opponents[(g_ep // len(stages)) % len(opponents)],
                "cpu_level": cpu_level,
                "slippi_port": 51441 + (ep_i % int(args.num_workers)) * 4 + (update % 2) * 2,
                "temperature": float(args.temperature),
                "opponent_temperature": float(args.opponent_temperature),
                "chunk_len": int(args.chunk_len),
                "gamma": float(args.gamma),
                "gae_lambda": float(args.gae_lambda),
                "recovery_bonus": float(args.recovery_bonus),
                "offstage_ad_penalty": float(args.offstage_ad_penalty),
                "stall_grace_frames": int(args.stall_grace_frames),
                "stall_penalty": float(args.stall_penalty),
                "max_match_frames": int(args.max_match_frames),
            }
            if opp_type == "selfplay" and sp_pool is not None:
                pool_id, opp_ckpt = sp_pool.sample(rollout_weights, latest_prob=0.40)
                task["opponent_char"] = target_char
                task["opponent_checkpoint"] = str(opp_ckpt)
                task["opponent_pool_id"] = pool_id
            elif opp_type == "slippi_ai":
                sai_char = cur_sai_chars[sai_counter % len(cur_sai_chars)]
                sai_counter += 1
                task["opponent_char"] = sai_char
                task["slippi_ai_model"] = str(resolve_slippi_ai_model(slippi_ai_models_dir, sai_char))
                task["slippi_ai_repo"] = str(slippi_ai_repo)
                if args.slippi_ai_temperature is not None:
                    task["slippi_ai_temperature"] = float(args.slippi_ai_temperature)
            elif opp_type == "smashbot":
                task["opponent_char"] = "FOX"
                task["smashbot_dir"] = str(smashbot_dir)
                task["smashbot_difficulty"] = cur_sb_diff
            tasks.append(task)

        all_chunks: List[Dict[str, np.ndarray]] = []
        ep_stats: List[Dict[str, Any]] = []

        with ProcessPoolExecutor(max_workers=int(args.num_workers), mp_context=mp_ctx) as pool:
            for wave_start in range(0, len(tasks), int(args.num_workers)):
                wave = tasks[wave_start : wave_start + int(args.num_workers)]
                futs = [pool.submit(collect_episode_worker, t) for t in wave]
                for fut in as_completed(futs):
                    try:
                        res = fut.result(timeout=280)
                    except Exception as exc:
                        print(f"  [Worker error] {exc}")
                        continue
                    if res.get("chunks") and res.get("stats"):
                        all_chunks.extend(res["chunks"])
                        ep_stats.append(res["stats"])

        if not all_chunks or not ep_stats:
            print(f"[RL Update {update:3d}] Warning: 0 valid episodes collected; retrying next update.")
            continue

        update_frames = sum(int(s["frames"]) for s in ep_stats)
        total_frames += update_frames
        total_episodes += len(ep_stats)

        if sp_pool is not None:
            for s in ep_stats:
                if s.get("opponent_type") == "selfplay":
                    sp_pool.record_result(s.get("opponent_pool_id"), int(s["win"]))
            sp_pool.save()

        torch.set_num_threads(int(args.learner_threads))
        ppo_stats = ppo_update(
            ac=ac,
            ref_model=ref_model,
            optimizer=optimizer,
            chunks=all_chunks,
            device=device,
            value_only=value_only,
            ppo_epochs=int(args.ppo_epochs),
            minibatch_chunks=int(args.minibatch_chunks),
            clip_eps=float(args.clip_eps),
            vf_coef=float(args.vf_coef),
            ent_coef=float(args.ent_coef),
            kl_coef=float(args.kl_coef),
            target_kl=float(args.target_kl),
            max_grad_norm=float(args.max_grad_norm),
            temperature=float(args.temperature),
        )

        del all_chunks
        gc.collect()

        n_ep = len(ep_stats)
        avg_rew = sum(s["total_reward"] for s in ep_stats) / n_ep
        avg_win = sum(s["win"] for s in ep_stats) / n_ep
        avg_st = sum(s["stocks_taken"] for s in ep_stats) / n_ep
        avg_sl = sum(s["stocks_lost"] for s in ep_stats) / n_ep
        avg_dd = sum(s["damage_dealt"] for s in ep_stats) / n_ep
        avg_dt = sum(s["damage_taken"] for s in ep_stats) / n_ep
        avg_sd = sum(s["self_destructs"] for s in ep_stats) / n_ep
        avg_ad = sum(s["air_dodges_per_min"] for s in ep_stats) / n_ep
        avg_oad = sum(s.get("offstage_ad_per_min", 0.0) for s in ep_stats) / n_ep
        avg_fr = sum(s["frames"] for s in ep_stats) / n_ep
        avg_sp = sum(s["effective_speed_x"] for s in ep_stats) / n_ep
        avg_rec = sum(s.get("recoveries", 0) for s in ep_stats) / n_ep
        sb_errs = sum(int(s.get("smashbot_errors", 0)) for s in ep_stats)
        sai_errs = sum(int(s.get("slippi_ai_errors", 0)) for s in ep_stats)
        elapsed = round(time.monotonic() - up_t0, 1)

        for s in ep_stats:
            rolling_wins.append(int(s["win"]))
            rolling_sds.append(int(s["self_destructs"]))
            ep_score = (
                (s["stocks_taken"] - s["stocks_lost"])
                + 0.005 * (s["damage_dealt"] - s["damage_taken"])
                - 0.4 * s["self_destructs"]
            )
            if is_league and s.get("opponent_type") == "slippi_ai":
                ep_score += 1.5 * float(s["win"]) + 0.35 * float(s["stocks_taken"])
            elif is_league and s.get("opponent_type") == "smashbot":
                ep_score += 1.0 * float(s["win"]) + 0.25 * float(s["stocks_taken"])
            rolling_scores.append(ep_score)

        stage_bonus = (league_stage_idx * 4.0) if staged_league else (0.0 if is_league else curriculum_idx * 4.0)
        cur_score = (sum(rolling_scores) / len(rolling_scores)) + stage_bonus
        improved = (not value_only) and (cur_score > best_score)
        if improved:
            best_score = cur_score
            save_rl_checkpoint(
                rl_best,
                ac,
                optimizer=None,
                config=config,
                extra={
                    "update": update,
                    "total_frames": total_frames,
                    "total_episodes": total_episodes,
                    "cpu_level": cpu_level,
                    "league_stage_idx": league_stage_idx,
                    "mode": args.mode,
                    "best_score": best_score,
                },
            )

        added_pool_id: Optional[str] = None
        if (
            is_league
            and sp_pool is not None
            and not value_only
            and int(args.pool_add_every) > 0
            and (update % int(args.pool_add_every) == 0)
        ):
            added_pool_id = sp_pool.add_snapshot(update, ac, config)

        cur_stage_num = (league_stage_idx + 1) if staged_league else 0
        if staged_league and not value_only:
            stage_updates += 1
            st_cfg = LEAGUE_STAGES[league_stage_idx]
            if league_stage_idx < len(LEAGUE_STAGES) - 1:
                win_ok = len(rolling_wins) >= 16 and (sum(rolling_wins) / len(rolling_wins)) >= float(st_cfg["min_win"])
                sd_ok = len(rolling_sds) >= 16 and (sum(rolling_sds) / len(rolling_sds)) <= float(st_cfg["max_sd"])
                cap_hit = stage_updates >= int(st_cfg["max_updates"])
                if (win_ok and sd_ok) or cap_hit:
                    reason = "criteria met" if (win_ok and sd_ok) else f"max_updates={st_cfg['max_updates']}"
                    league_stage_idx += 1
                    stage_updates = 0
                    rolling_wins.clear()
                    rolling_sds.clear()
                    rolling_scores.clear()
                    nxt = LEAGUE_STAGES[league_stage_idx]
                    print(
                        f"  >>> LEAGUE STAGE ADVANCED ({reason}) -> Stage {nxt['stage_num']} ({nxt['name']}): "
                        f"mix={nxt['mix']}, SB diff={nxt['smashbot_difficulty']}, CPU Lv.{nxt['cpu_level']}, "
                        f"SAI={nxt['sai_chars']} <<<"
                    )

        if (
            not is_league
            and not value_only
            and len(rolling_wins) >= 16
            and (sum(rolling_wins) / len(rolling_wins)) >= 0.65
            and (sum(rolling_sds) / len(rolling_sds)) <= 1.0
            and curriculum_idx < len(CURRICULUM_LEVELS) - 1
        ):
            curriculum_idx += 1
            rolling_wins.clear()
            rolling_sds.clear()
            rolling_scores.clear()
            print(f"  >>> CURRICULUM ADVANCED -> Lv.{CURRICULUM_LEVELS[curriculum_idx]} CPU! <<<")

        save_rl_checkpoint(
            rl_latest,
            ac,
            optimizer=optimizer,
            config=config,
            extra={
                "update": update,
                "total_frames": total_frames,
                "total_episodes": total_episodes,
                "curriculum_idx": curriculum_idx,
                "league_stage_idx": league_stage_idx,
                "stage_updates": stage_updates,
                "mode": args.mode,
                "best_score": best_score,
            },
        )

        row: Dict[str, Any] = {
            "step": total_frames,
            "episode": total_episodes,
            "update": update,
            "cpu_level": cpu_level,
            "reward": round(avg_rew, 4),
            "win_rate": round(avg_win, 4),
            "stocks_taken": round(avg_st, 3),
            "stocks_lost": round(avg_sl, 3),
            "damage_dealt": round(avg_dd, 1),
            "damage_taken": round(avg_dt, 1),
            "self_destructs": round(avg_sd, 3),
            "air_dodges_per_min": round(avg_ad, 2),
            "avg_match_frames": round(avg_fr, 1),
            "avg_speed_x": round(avg_sp, 2),
            "policy_loss": round(ppo_stats["policy_loss"], 5),
            "value_loss": round(ppo_stats["value_loss"], 5),
            "entropy": round(ppo_stats["entropy"], 4),
            "kl_div": round(ppo_stats["kl_div"], 5),
            "bc_kl": round(ppo_stats["bc_kl"], 4),
            "elapsed_sec": elapsed,
        }
        if is_league:
            sp_w = _subset_avg(ep_stats, "selfplay", "win")
            sp_st = _subset_avg(ep_stats, "selfplay", "stocks_taken")
            sp_sd = _subset_avg(ep_stats, "selfplay", "self_destructs")
            sai_w = _subset_avg(ep_stats, "slippi_ai", "win")
            sai_st = _subset_avg(ep_stats, "slippi_ai", "stocks_taken")
            sai_sd = _subset_avg(ep_stats, "slippi_ai", "self_destructs")
            sb_w = _subset_avg(ep_stats, "smashbot", "win")
            sb_st = _subset_avg(ep_stats, "smashbot", "stocks_taken")
            sb_sd = _subset_avg(ep_stats, "smashbot", "self_destructs")
            cpu_w = _subset_avg(ep_stats, "cpu", "win")
            cpu_st = _subset_avg(ep_stats, "cpu", "stocks_taken")
            cpu_sd = _subset_avg(ep_stats, "cpu", "self_destructs")
            row.update(
                {
                    "offstage_ad_per_min": round(avg_oad, 2),
                    "sp_win_rate": "" if sp_w is None else round(sp_w, 4),
                    "sp_stocks_taken": "" if sp_st is None else round(sp_st, 3),
                    "sp_sd": "" if sp_sd is None else round(sp_sd, 3),
                    "sai_win_rate": "" if sai_w is None else round(sai_w, 4),
                    "sai_stocks_taken": "" if sai_st is None else round(sai_st, 3),
                    "sai_sd": "" if sai_sd is None else round(sai_sd, 3),
                    "sb_win_rate": "" if sb_w is None else round(sb_w, 4),
                    "sb_stocks_taken": "" if sb_st is None else round(sb_st, 3),
                    "sb_sd": "" if sb_sd is None else round(sb_sd, 3),
                    "cpu_win_rate": "" if cpu_w is None else round(cpu_w, 4),
                    "cpu_stocks_taken": "" if cpu_st is None else round(cpu_st, 3),
                    "cpu_sd": "" if cpu_sd is None else round(cpu_sd, 3),
                    "recoveries": round(avg_rec, 2),
                    "pool_size": len(sp_pool.entries) if sp_pool is not None else 0,
                    "sb_errors": sb_errs,
                    "sai_errors": sai_errs,
                    "league_stage": cur_stage_num,
                }
            )

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_header)
            if write_header:
                writer.writeheader()
                write_header = False
            writer.writerow(row)

        _refresh_dashboard(project_root)

        tag = " [VF-WARMUP]" if value_only else (" *BEST*" if improved else "")
        if added_pool_id:
            tag += f" [+POOL:{added_pool_id}]"
        if is_league:
            sp_s = f"{sp_w*100:3.0f}%" if sp_w is not None else "--"
            sai_s = f"{sai_w*100:3.0f}%({sai_st:.1f}st)" if (sai_w is not None and sai_st is not None) else "--"
            sb_s = f"{sb_w*100:3.0f}%({sb_st:.1f}st)" if (sb_w is not None and sb_st is not None) else "--"
            cpu_s = f"{cpu_w*100:3.0f}%" if cpu_w is not None else "--"
            st_lbl = f" S{cur_stage_num}" if staged_league else ""
            print(
                f"[LG{st_lbl} Upd {update:3d} | {total_frames:9,d}f | {total_episodes:4d}ep] "
                f"rew={avg_rew:+.3f} | win={avg_win*100:4.1f}% (SP:{sp_s} SAI:{sai_s} SB:{sb_s} CPU:{cpu_s}) | "
                f"st={avg_st:.2f}-{avg_sl:.2f} | dmg={avg_dd:5.1f}/{avg_dt:5.1f} | "
                f"sd={avg_sd:.2f} ad={avg_ad:.1f}(off:{avg_oad:.1f}) | kl={ppo_stats['bc_kl']:.3f} | "
                f"spd={avg_sp:.1f}x | {elapsed:.1f}s{tag}"
            )
        else:
            print(
                f"[RL Upd {update:3d} | Lv.{cpu_level} | {total_frames:8,d}f | {total_episodes:4d}ep] "
                f"rew={avg_rew:+.3f} | win={avg_win*100:4.1f}% | st={avg_st:.2f}-{avg_sl:.2f} | "
                f"dmg={avg_dd:5.1f}/{avg_dt:5.1f} | sd={avg_sd:.2f} | ad/m={avg_ad:.1f} | "
                f"vf={ppo_stats['value_loss']:.3f} | bc_kl={ppo_stats['bc_kl']:.3f} | "
                f"spd={avg_sp:.1f}x | {elapsed:.1f}s{tag}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Recurrent PPO RL training (Curriculum or 4-Way Mixed League).")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--mode", choices=["curriculum", "league"], default="curriculum")
    parser.add_argument("--bc-checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--init-rl", type=Path, default=None)
    parser.add_argument("--seed-pool", type=Path, nargs="+", default=None)
    parser.add_argument("--resume-rl", type=Path, default=None)
    parser.add_argument("--iso-path", type=str, required=True)
    parser.add_argument("--dolphin-path", type=str, default="~/slippi-exiai/squashfs-root/AppRun")
    parser.add_argument("--num-updates", type=int, default=80)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--episodes-per-update", type=int, default=8)
    parser.add_argument("--league-mix", type=int, nargs="+", default=[2, 2, 2, 2])
    parser.add_argument("--staged-league", action="store_true", help="Enable 3-stage League difficulty curriculum.")
    parser.add_argument("--start-league-stage", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--smashbot-dir", type=Path, default=Path("external/SmashBot"))
    parser.add_argument("--smashbot-difficulty", type=int, default=4)
    parser.add_argument("--slippi-ai-repo", type=Path, default=Path("external/slippi-ai"))
    parser.add_argument("--slippi-ai-models-dir", type=Path, default=Path("external/slippi-ai-models"))
    parser.add_argument("--slippi-ai-chars", nargs="+", default=None)
    parser.add_argument("--pool-add-every", type=int, default=15)
    parser.add_argument("--pool-max-size", type=int, default=12)
    parser.add_argument("--recovery-bonus", type=float, default=0.0)
    parser.add_argument("--offstage-ad-penalty", type=float, default=0.25)
    parser.add_argument("--stall-grace-frames", type=int, default=180)
    parser.add_argument("--stall-penalty", type=float, default=0.0008)
    parser.add_argument("--start-cpu-level", type=int, default=3)
    parser.add_argument("--stages", nargs="+", default=None)
    parser.add_argument("--opponents", nargs="+", default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--opponent-temperature", type=float, default=1.0)
    parser.add_argument("--slippi-ai-temperature", type=float, default=None)
    parser.add_argument("--chunk-len", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-chunks", type=int, default=32)
    parser.add_argument("--actor-lr", type=float, default=2.5e-5)
    parser.add_argument("--critic-lr", type=float, default=1.0e-4)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--kl-coef", type=float, default=0.08)
    parser.add_argument("--target-kl", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--value-warmup-updates", type=int, default=2)
    parser.add_argument("--max-match-frames", type=int, default=18000)
    parser.add_argument("--learner-threads", type=int, default=8)
    args = parser.parse_args()

    run_rl_training(args)


if __name__ == "__main__":
    main()
