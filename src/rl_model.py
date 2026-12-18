"""Recurrent Actor-Critic wrapper around MeleeBCModel for PPO fine-tuning with frozen BC KL anchor."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import BUTTON_NAMES
from src.model import GRUTrunk, MeleeBCModel, build_model


class ValueHead(nn.Module):
    """State-value head attached to the GRU trunk output; zero-initialized final layer for clean BC warmup."""

    def __init__(self, input_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


class MeleeActorCritic(nn.Module):
    """Wraps a MeleeBCModel (actor) and a ValueHead (critic) with exact autoregressive log-prob/entropy/KL."""

    def __init__(self, actor: MeleeBCModel) -> None:
        super().__init__()
        assert isinstance(actor.trunk, GRUTrunk), "Recurrent PPO requires GRUTrunk."
        self.actor = actor
        self.value_head = ValueHead(input_dim=int(actor.trunk.output_dim))
        self.categorical_buttons = bool(getattr(actor.head, "categorical_buttons", False))

    @torch.no_grad()
    def act_step(
        self,
        cont: torch.Tensor,
        self_action: torch.Tensor,
        opp_action: torch.Tensor,
        stage_idx: torch.Tensor,
        opp_char: Optional[torch.Tensor] = None,
        self_char: Optional[torch.Tensor] = None,
        prev_main: Optional[torch.Tensor] = None,
        prev_cstick: Optional[torch.Tensor] = None,
        prev_buttons: Optional[torch.Tensor] = None,
        proj: Optional[torch.Tensor] = None,
        hx: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> Tuple[int, torch.Tensor, int, int, float, float, torch.Tensor]:
        """Run one live step (B=1, L=1) and sample joint autoregressive action + log_prob + V(s)."""
        temp = max(float(temperature), 1e-4)
        feat, h_next = self.actor.encode_and_trunk(
            cont,
            self_action,
            opp_action,
            stage_idx,
            opp_char=opp_char,
            self_char=self_char,
            prev_main=prev_main,
            prev_cstick=prev_cstick,
            prev_buttons=prev_buttons,
            proj=proj,
            hx=hx,
            return_hidden=True,
            return_seq=False,
        )
        value = float(self.value_head(feat)[0].item())

        btn_logits = self.actor.head.predict_buttons(feat)[0] / temp
        if self.categorical_buttons:
            btn_dist = torch.distributions.Categorical(logits=btn_logits)
            btn_idx_t = btn_dist.sample()
            logp_btn = btn_dist.log_prob(btn_idx_t)
            btn_idx = int(btn_idx_t.item())
            btn_cond = self.actor.head.combo_table[btn_idx].to(device=feat.device, dtype=feat.dtype)
        else:
            btn_dist = torch.distributions.Bernoulli(logits=btn_logits)
            btn_cond = btn_dist.sample().to(dtype=feat.dtype)
            logp_btn = btn_dist.log_prob(btn_cond).sum(dim=-1)
            btn_idx = -1

        main_logits_b, cstick_logits_b = self.actor.head.predict_sticks(feat, btn_cond=btn_cond.unsqueeze(0))
        main_dist = torch.distributions.Categorical(logits=main_logits_b[0] / temp)
        cstick_dist = torch.distributions.Categorical(logits=cstick_logits_b[0] / temp)

        main_t = main_dist.sample()
        cstick_t = cstick_dist.sample()
        joint_logp = float((logp_btn + main_dist.log_prob(main_t) + cstick_dist.log_prob(cstick_t)).item())

        return (
            btn_idx,
            btn_cond.cpu(),
            int(main_t.item()),
            int(cstick_t.item()),
            joint_logp,
            value,
            h_next,
        )

    def evaluate_chunks(
        self,
        obs: Dict[str, torch.Tensor],
        actions: Dict[str, torch.Tensor],
        hx_init: torch.Tensor,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Evaluate (B, L) recurrent chunks from stored hx_init -> (log_prob, entropy, values, logits_tuple)."""
        temp = max(float(temperature), 1e-4)
        feat, _ = self.actor.encode_and_trunk(
            obs["cont"],
            obs["self_action"],
            obs["opp_action"],
            obs["stage_idx"],
            opp_char=obs.get("opp_char"),
            self_char=obs.get("self_char"),
            prev_main=obs.get("prev_main"),
            prev_cstick=obs.get("prev_cstick"),
            prev_buttons=obs.get("prev_buttons"),
            proj=obs.get("proj"),
            hx=hx_init,
            return_hidden=True,
            return_seq=True,
        )
        values = self.value_head(feat)  # (B, L)

        btn_logits = self.actor.head.predict_buttons(feat) / temp
        btn_vec = actions["btn_vec"].to(dtype=feat.dtype)  # (B, L, 5)
        if self.categorical_buttons:
            btn_dist = torch.distributions.Categorical(logits=btn_logits)
            logp_btn = btn_dist.log_prob(actions["btn_combo"])
            ent_btn = btn_dist.entropy()
        else:
            btn_dist = torch.distributions.Bernoulli(logits=btn_logits)
            logp_btn = btn_dist.log_prob(btn_vec).sum(dim=-1)
            ent_btn = btn_dist.entropy().sum(dim=-1)

        main_logits, cstick_logits = self.actor.head.predict_sticks(feat, btn_cond=btn_vec)
        main_logits = main_logits / temp
        cstick_logits = cstick_logits / temp

        main_dist = torch.distributions.Categorical(logits=main_logits)
        cstick_dist = torch.distributions.Categorical(logits=cstick_logits)

        logp = logp_btn + main_dist.log_prob(actions["main"]) + cstick_dist.log_prob(actions["cstick"])
        entropy = ent_btn + main_dist.entropy() + cstick_dist.entropy()
        return logp, entropy, values, (btn_logits, main_logits, cstick_logits)


@torch.no_grad()
def forward_bc_reference_logits(
    ref_model: MeleeBCModel,
    obs: Dict[str, torch.Tensor],
    btn_vec: torch.Tensor,
    hx_init: torch.Tensor,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute frozen BC reference logits conditioned on taken btn_vec for exact KL anchoring."""
    temp = max(float(temperature), 1e-4)
    feat, _ = ref_model.encode_and_trunk(
        obs["cont"],
        obs["self_action"],
        obs["opp_action"],
        obs["stage_idx"],
        opp_char=obs.get("opp_char"),
        self_char=obs.get("self_char"),
        prev_main=obs.get("prev_main"),
        prev_cstick=obs.get("prev_cstick"),
        prev_buttons=obs.get("prev_buttons"),
        proj=obs.get("proj"),
        hx=hx_init,
        return_hidden=True,
        return_seq=True,
    )
    btn_logits = ref_model.head.predict_buttons(feat) / temp
    main_logits, cstick_logits = ref_model.head.predict_sticks(feat, btn_cond=btn_vec.to(dtype=feat.dtype))
    return btn_logits, main_logits / temp, cstick_logits / temp


def _categorical_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """Exact KL(Cat(p_logits) || Cat(q_logits)) along last dimension."""
    log_p = F.log_softmax(p_logits, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1)


def _bernoulli_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """Exact sum of independent Bernoulli KLs along last dimension."""
    p = torch.sigmoid(p_logits).clamp(1e-6, 1.0 - 1e-6)
    q = torch.sigmoid(q_logits).clamp(1e-6, 1.0 - 1e-6)
    return (p * (p.log() - q.log()) + (1.0 - p) * ((1.0 - p).log() - (1.0 - q).log())).sum(dim=-1)


def compute_exact_bc_kl(
    actor_logits: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ref_logits: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    categorical_buttons: bool,
) -> torch.Tensor:
    """Exact analytical per-frame KL(pi_theta || pi_BC) summed across buttons, main stick, and C-stick."""
    ab, am, ac = actor_logits
    rb, rm, rc = ref_logits
    kl_btn = _categorical_kl(ab, rb) if categorical_buttons else _bernoulli_kl(ab, rb)
    kl_main = _categorical_kl(am, rm)
    kl_cstick = _categorical_kl(ac, rc)
    return kl_btn + kl_main + kl_cstick


def load_actor_critic_from_bc(
    bc_checkpoint_path: Path,
    device: torch.device,
) -> Tuple[MeleeActorCritic, MeleeBCModel, Dict[str, Any]]:
    """Build trainable ActorCritic and frozen BC reference model from a saved BC checkpoint."""
    ckpt = torch.load(bc_checkpoint_path, map_location=device, weights_only=False)
    config: Dict[str, Any] = ckpt["config"]

    actor = build_model(config).to(device)
    actor.load_state_dict(ckpt["model_state_dict"])
    ac = MeleeActorCritic(actor).to(device)

    ref_model = build_model(config).to(device)
    ref_model.load_state_dict(ckpt["model_state_dict"])
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    return ac, ref_model, config


def save_rl_checkpoint(
    path: Path,
    ac: MeleeActorCritic,
    optimizer: Optional[torch.optim.Optimizer],
    config: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save RL checkpoint in a format 100% loadable by eval_live.py (`model_state_dict` = actor weights)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": ac.actor.state_dict(),
        "value_head_state_dict": ac.value_head.state_dict(),
        "config": config,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra is not None:
        payload.update(extra)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
