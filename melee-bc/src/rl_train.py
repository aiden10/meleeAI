"""Recurrent PPO fine-tuning loop for Melee BC agents in parallel WSL2 ExiAI Dolphin instances."""

from __future__ import annotations

import argparse
import csv
import gc
import multiprocessing
import random
import shutil
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.rl_env import collect_episode_worker
from src.rl_model import (
    MeleeActorCritic,
    compute_exact_bc_kl,
    forward_bc_reference_logits,
    load_actor_critic_from_bc,
    save_rl_checkpoint,
)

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

CURRICULUM_LEVELS = (3, 5, 7, 9)
DEFAULT_STAGES = ("BATTLEFIELD", "FINAL_DESTINATION", "YOSHIS_STORY", "DREAM_LAND_64", "POKEMON_STADIUM")
DEFAULT_OPPONENTS = ("MARTH", "FOX", "FALCO", "CPTFALCON")


def _refresh_dashboard(project_root: Path) -> None:
    try:
        from visualize import build_dashboard

        build_dashboard(project_root / "state", project_root / "dashboard.html")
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
    actions = {
        "btn_combo": torch.from_numpy(np.stack([c["act_btn_combo"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "btn_vec": torch.from_numpy(np.stack([c["act_btn_vec"] for c in sel], axis=0)).to(device=device, dtype=torch.float32),
        "main": torch.from_numpy(np.stack([c["act_main"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
        "cstick": torch.from_numpy(np.stack([c["act_cstick"] for c in sel], axis=0)).to(device=device, dtype=torch.long),
    }
    # hx_init stored as (num_layers, hidden_dim) -> stack to (num_layers, B, hidden_dim)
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
    kl_coef: float = 0.04,
    target_kl: float = 0.05,
    max_grad_norm: float = 0.5,
    temperature: float = 1.0,
) -> Dict[str, float]:
    """Run Recurrent PPO mini-batch updates with deterministic actor eval() mode (no dropout ratio corruption)."""
    # Keep actor in eval() mode so dropout & prev_action span dropout don't distort PPO importance ratios
    ac.actor.eval()
    ac.value_head.train()

    for p in ac.actor.parameters():
        p.requires_grad_(not value_only)
    for p in ac.value_head.parameters():
        p.requires_grad_(True)

    # Global advantage normalization across all valid frames in the rollout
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

            # Value loss (clipped to stabilize critic)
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

                # Exact KL divergence against frozen BC reference model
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


def run_rl_training(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root).resolve()
    ckpt_dir = project_root / "checkpoints"
    state_dir = project_root / "state"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    bc_anchor_path = args.bc_checkpoint if args.bc_checkpoint.is_absolute() else (project_root / args.bc_checkpoint)
    if not bc_anchor_path.is_file():
        raise FileNotFoundError(f"BC checkpoint not found: {bc_anchor_path}")

    ac, ref_model, config = load_actor_critic_from_bc(bc_anchor_path, device=device)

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
    best_score = -1e9

    rl_latest = ckpt_dir / "rl_latest.pt"
    rl_best = ckpt_dir / "rl_best.pt"
    rollout_weights = ckpt_dir / "_rl_rollout_weights.pt"
    ref_weights_file = ckpt_dir / "_rl_bc_anchor.pt"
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
            start_update = int(r_ckpt.get("update", 0)) + 1
            total_frames = int(r_ckpt.get("total_frames", 0))
            total_episodes = int(r_ckpt.get("total_episodes", 0))
            curriculum_idx = int(r_ckpt.get("curriculum_idx", curriculum_idx))
            best_score = float(r_ckpt.get("best_score", best_score))
            print(
                f"Resumed RL from {res_p.name}: update={start_update}, frames={total_frames:,}, "
                f"episodes={total_episodes}, cpu_level={CURRICULUM_LEVELS[curriculum_idx]}, best_score={best_score:.3f}"
            )

    csv_path = state_dir / "rl_metrics.csv"
    write_header = not csv_path.exists()

    rolling_wins: Deque[int] = deque(maxlen=16)
    rolling_sds: Deque[int] = deque(maxlen=16)
    rolling_scores: Deque[float] = deque(maxlen=16)

    mp_ctx = multiprocessing.get_context("spawn")
    stages = list(args.stages) if args.stages else list(DEFAULT_STAGES)
    opponents = list(args.opponents) if args.opponents else list(DEFAULT_OPPONENTS)

    print(
        f"RL PPO starting from {bc_anchor_path.name}: updates={start_update}..{start_update + args.num_updates - 1}, "
        f"workers={args.num_workers}, eps/update={args.episodes_per_update}, "
        f"cpu_level={CURRICULUM_LEVELS[curriculum_idx]}, kl_coef={args.kl_coef}, "
        f"actor_lr={args.actor_lr:.1e}, critic_lr={args.critic_lr:.1e}, "
        f"value_warmup={args.value_warmup_updates}"
    )

    for update in range(start_update, start_update + int(args.num_updates)):
        up_t0 = time.monotonic()
        cpu_level = CURRICULUM_LEVELS[curriculum_idx]
        value_only = update <= int(args.value_warmup_updates)

        # Save snapshot for worker processes
        save_rl_checkpoint(rollout_weights, ac, optimizer=None, config=config)

        tasks: List[Dict[str, Any]] = []
        for ep_i in range(int(args.episodes_per_update)):
            g_ep = total_episodes + ep_i
            tasks.append(
                {
                    "weights_path": str(rollout_weights),
                    "ref_weights_path": str(ref_weights_file),
                    "iso_path": str(args.iso_path),
                    "dolphin_path": str(args.dolphin_path),
                    "stage": stages[g_ep % len(stages)],
                    "opponent_char": opponents[(g_ep // len(stages)) % len(opponents)],
                    "cpu_level": cpu_level,
                    "slippi_port": 51441 + (ep_i % int(args.num_workers)) * 4 + (update % 2) * 2,
                    "temperature": float(args.temperature),
                    "chunk_len": int(args.chunk_len),
                    "gamma": float(args.gamma),
                    "gae_lambda": float(args.gae_lambda),
                    "max_match_frames": int(args.max_match_frames),
                }
            )

        all_chunks: List[Dict[str, np.ndarray]] = []
        ep_stats: List[Dict[str, Any]] = []

        # Collect episodes in parallel waves so port collisions never occur
        with ProcessPoolExecutor(max_workers=int(args.num_workers), mp_context=mp_ctx) as pool:
            for wave_start in range(0, len(tasks), int(args.num_workers)):
                wave = tasks[wave_start : wave_start + int(args.num_workers)]
                futs = [pool.submit(collect_episode_worker, t) for t in wave]
                for fut in as_completed(futs):
                    try:
                        res = fut.result(timeout=240)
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

        # Learner update with multi-threaded CPU BLAS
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
        avg_fr = sum(s["frames"] for s in ep_stats) / n_ep
        avg_sp = sum(s["effective_speed_x"] for s in ep_stats) / n_ep
        elapsed = round(time.monotonic() - up_t0, 1)

        for s in ep_stats:
            rolling_wins.append(int(s["win"]))
            rolling_sds.append(int(s["self_destructs"]))
            ep_score = (s["stocks_taken"] - s["stocks_lost"]) + 0.005 * (s["damage_dealt"] - s["damage_taken"]) - 0.3 * s["self_destructs"]
            rolling_scores.append(ep_score)

        # Checkpoint selection based on rolling gameplay score + curriculum tier bonus
        cur_score = (sum(rolling_scores) / len(rolling_scores)) + curriculum_idx * 4.0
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
                    "best_score": best_score,
                },
            )

        # Auto-advance CPU level when rolling 16-match win rate >= 65% and SDs <= 1.0
        if (
            not value_only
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
                "best_score": best_score,
            },
        )

        row = {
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
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=RL_METRICS_HEADER)
            if write_header:
                writer.writeheader()
                write_header = False
            writer.writerow(row)

        _refresh_dashboard(project_root)

        tag = " [VF-WARMUP]" if value_only else (" *BEST*" if improved else "")
        print(
            f"[RL Upd {update:3d} | Lv.{cpu_level} | {total_frames:8,d}f | {total_episodes:4d}ep] "
            f"rew={avg_rew:+.3f} | win={avg_win*100:4.1f}% | st={avg_st:.2f}-{avg_sl:.2f} | "
            f"dmg={avg_dd:5.1f}/{avg_dt:5.1f} | sd={avg_sd:.2f} | ad/m={avg_ad:.1f} | "
            f"vf={ppo_stats['value_loss']:.3f} | bc_kl={ppo_stats['bc_kl']:.3f} | "
            f"spd={avg_sp:.1f}x | {elapsed:.1f}s{tag}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Recurrent PPO RL fine-tuning for Melee BC agent.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--bc-checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--resume-rl", type=Path, default=None)
    parser.add_argument("--iso-path", type=str, required=True)
    parser.add_argument("--dolphin-path", type=str, default="~/slippi-exiai/squashfs-root/AppRun")
    parser.add_argument("--num-updates", type=int, default=80)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--episodes-per-update", type=int, default=8)
    parser.add_argument("--start-cpu-level", type=int, default=3)
    parser.add_argument("--stages", nargs="+", default=None)
    parser.add_argument("--opponents", nargs="+", default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--chunk-len", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-chunks", type=int, default=32)
    parser.add_argument("--actor-lr", type=float, default=3.0e-5)
    parser.add_argument("--critic-lr", type=float, default=1.0e-4)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--target-kl", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--value-warmup-updates", type=int, default=2)
    parser.add_argument("--max-match-frames", type=int, default=18000)
    parser.add_argument("--learner-threads", type=int, default=8)
    args = parser.parse_args()

    run_rl_training(args)


if __name__ == "__main__":
    main()
