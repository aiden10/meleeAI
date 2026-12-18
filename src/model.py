"""Modular BC architecture v2: FrameEncoder (28 cont + opp_char + prev_action span dropout), GRUTrunk, Autoregressive ControllerHead."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.constants import (
    BUTTON_COMBO_VECTORS,
    BUTTON_NAMES,
    CONT_DIM_V1,
    CSTICK_CENTROIDS,
    MAIN_STICK_CENTROIDS_V1,
    OPP_CHAR_VOCAB,
    SELF_CHAR_VOCAB,
)


def _generate_span_dropout_mask(
    batch_size: int,
    seq_len: int,
    drop_prob: float,
    min_span: int,
    max_span: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate a (B, L) boolean mask of contiguous random spans (4..16 frames) at ~drop_prob rate."""
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
    if drop_prob <= 0.0 or seq_len <= 0:
        return mask

    mean_span = 0.5 * (min_span + max_span)
    # Approximate start rate so union of spans covers ~drop_prob
    p_start = min(0.5, -float(torch.log(torch.tensor(max(1.0 - drop_prob, 1e-4))).item()) / max(mean_span, 1.0))
    starts = torch.rand((batch_size, seq_len), device=device) < p_start
    span_lens = torch.randint(min_span, max_span + 1, (batch_size, seq_len), device=device)

    nz = starts.nonzero(as_tuple=False)
    if nz.numel() == 0:
        return mask

    # Mark each sampled span (vectorized over positions via max offset loop up to max_span)
    b_idx = nz[:, 0]
    t_idx = nz[:, 1]
    lengths = span_lens[b_idx, t_idx]
    offsets = torch.arange(max_span, device=device).unsqueeze(0)  # (1, max_span)
    valid = offsets < lengths.unsqueeze(1)  # (N_spans, max_span)
    pos = t_idx.unsqueeze(1) + offsets  # (N_spans, max_span)
    valid = valid & (pos < seq_len)
    b_exp = b_idx.unsqueeze(1).expand_as(pos)
    mask[b_exp[valid], pos[valid]] = True
    return mask


class FrameEncoder(nn.Module):
    """Embeds categorical IDs, optional opp_char, optional prev_action (with span dropout), and cont features."""

    def __init__(
        self,
        cont_dim: int = CONT_DIM_V1,
        self_action_vocab: int = 400,
        self_action_emb_dim: int = 32,
        opp_action_vocab: int = 342,
        opp_action_emb_dim: int = 16,
        stage_vocab: int = 5,
        stage_emb_dim: int = 4,
        opp_char_vocab: int = 0,
        opp_char_emb_dim: int = 8,
        self_char_vocab: int = 0,
        self_char_emb_dim: int = 8,
        use_prev_action: bool = False,
        num_main_classes: int = len(MAIN_STICK_CENTROIDS_V1),
        prev_main_emb_dim: int = 8,
        prev_cstick_emb_dim: int = 4,
        prev_action_dropout: float = 0.4,
        prev_action_span_min: int = 4,
        prev_action_span_max: int = 16,
        proj_dim: int = 0,
    ) -> None:
        super().__init__()
        self.cont_dim = int(cont_dim)
        self.self_action_emb = nn.Embedding(self_action_vocab, self_action_emb_dim)
        self.opp_action_emb = nn.Embedding(opp_action_vocab, opp_action_emb_dim)
        self.stage_emb = nn.Embedding(stage_vocab, stage_emb_dim)

        dim = cont_dim + self_action_emb_dim + opp_action_emb_dim + stage_emb_dim

        self.use_opp_char = int(opp_char_vocab) > 0
        if self.use_opp_char:
            self.opp_char_emb: Optional[nn.Embedding] = nn.Embedding(opp_char_vocab, opp_char_emb_dim)
            dim += opp_char_emb_dim
        else:
            self.opp_char_emb = None

        self.use_self_char = int(self_char_vocab) > 0
        if self.use_self_char:
            self.self_char_emb: Optional[nn.Embedding] = nn.Embedding(self_char_vocab, self_char_emb_dim)
            dim += self_char_emb_dim
        else:
            self.self_char_emb = None

        self.use_prev_action = bool(use_prev_action)
        self.prev_main_mask_id = int(num_main_classes)
        self.prev_cstick_mask_id = len(CSTICK_CENTROIDS)  # 5
        self.prev_action_dropout = float(prev_action_dropout)
        self.prev_action_span_min = int(prev_action_span_min)
        self.prev_action_span_max = int(prev_action_span_max)

        if self.use_prev_action:
            self.prev_main_emb: Optional[nn.Embedding] = nn.Embedding(num_main_classes + 1, prev_main_emb_dim)
            self.prev_cstick_emb: Optional[nn.Embedding] = nn.Embedding(len(CSTICK_CENTROIDS) + 1, prev_cstick_emb_dim)
            dim += prev_main_emb_dim + prev_cstick_emb_dim + len(BUTTON_NAMES)
        else:
            self.prev_main_emb = None
            self.prev_cstick_emb = None

        self.output_dim = dim
        self.proj_dim = int(proj_dim)
        if self.proj_dim > 0:
            self.proj_net: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(self.proj_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Linear(32, self.output_dim),
            )
            # Zero-initialized residual projection: exact 0.0 at BC->RL handoff (zero OOD shock!)
            nn.init.zeros_(self.proj_net[-1].weight)
            nn.init.zeros_(self.proj_net[-1].bias)
        else:
            self.proj_net = None

    def forward(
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
    ) -> torch.Tensor:
        parts = [
            cont,
            self.self_action_emb(self_action),
            self.opp_action_emb(opp_action),
            self.stage_emb(stage_idx),
        ]

        if self.use_opp_char and self.opp_char_emb is not None:
            if opp_char is None:
                opp_char = torch.full_like(stage_idx, OPP_CHAR_VOCAB - 1)
            parts.append(self.opp_char_emb(opp_char))

        if self.use_self_char and self.self_char_emb is not None:
            if self_char is None:
                self_char = torch.full_like(stage_idx, SELF_CHAR_VOCAB - 1)
            parts.append(self.self_char_emb(self_char))

        if self.use_prev_action and self.prev_main_emb is not None and self.prev_cstick_emb is not None:
            bsz, seq_len = self_action.shape
            device = cont.device
            if prev_main is None:
                pm = torch.full((bsz, seq_len), self.prev_main_mask_id, dtype=torch.long, device=device)
            else:
                pm = prev_main.clone()
            if prev_cstick is None:
                pc = torch.full((bsz, seq_len), self.prev_cstick_mask_id, dtype=torch.long, device=device)
            else:
                pc = prev_cstick.clone()
            if prev_buttons is None:
                pb = torch.zeros((bsz, seq_len, len(BUTTON_NAMES)), dtype=cont.dtype, device=device)
            else:
                pb = prev_buttons.to(dtype=cont.dtype).clone()

            if self.training and self.prev_action_dropout > 0.0:
                drop_mask = _generate_span_dropout_mask(
                    batch_size=bsz,
                    seq_len=seq_len,
                    drop_prob=self.prev_action_dropout,
                    min_span=self.prev_action_span_min,
                    max_span=self.prev_action_span_max,
                    device=device,
                )
                pm = pm.masked_fill(drop_mask, self.prev_main_mask_id)
                pc = pc.masked_fill(drop_mask, self.prev_cstick_mask_id)
                pb = pb.masked_fill(drop_mask.unsqueeze(-1), 0.0)

            parts.append(self.prev_main_emb(pm))
            parts.append(self.prev_cstick_emb(pc))
            parts.append(pb)

        out = torch.cat(parts, dim=-1)
        if self.proj_net is not None and proj is not None:
            out = out + self.proj_net(proj.to(dtype=out.dtype))
        return out


class MLPTrunk(nn.Module):
    """v1 concatenated-frame MLP trunk: (B, K, D) -> (B, 256)."""

    def __init__(self, frame_dim: int = 77, context_frames: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        in_dim = frame_dim * context_frames
        self.output_dim = 256
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, self.output_dim),
            nn.LayerNorm(self.output_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        return self.net(x.reshape(bsz, -1))


class GRUTrunk(nn.Module):
    """v2 swappable GRU trunk: supports stateful sequence-to-sequence training and live hidden-state carryover."""

    def __init__(
        self,
        frame_dim: int = 77,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.output_dim = int(hidden_dim)
        self.gru = nn.GRU(
            input_size=frame_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def init_hidden(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((self.num_layers, batch_size, self.hidden_dim), device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        return_seq: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        out, h_n = self.gru(x, hx)
        feat = out if return_seq else out[:, -1, :]
        if return_hidden:
            return feat, h_n
        return feat


class ControllerHead(nn.Module):
    """Multi-discrete head (supports legacy parallel v1, autoregressive BCE v2, and categorical button-combo v3)."""

    def __init__(
        self,
        input_dim: int = 256,
        num_main_classes: int = len(MAIN_STICK_CENTROIDS_V1),
        autoregressive: bool = False,
        categorical_buttons: bool = False,
    ) -> None:
        super().__init__()
        self.autoregressive = bool(autoregressive)
        self.categorical_buttons = bool(categorical_buttons)
        self.num_main_classes = int(num_main_classes)
        n_btn = len(BUTTON_NAMES)
        n_combos = len(BUTTON_COMBO_VECTORS)
        n_c = len(CSTICK_CENTROIDS)
        self.register_buffer("combo_table", torch.from_numpy(BUTTON_COMBO_VECTORS.copy()), persistent=False)

        if self.autoregressive:
            if self.categorical_buttons:
                self.button_combo_head: Optional[nn.Linear] = nn.Linear(input_dim, n_combos)
                self.button_head: Optional[nn.Linear] = None
            else:
                self.button_head = nn.Linear(input_dim, n_btn)
                self.button_combo_head = None
            self.main_stick_head = nn.Sequential(
                nn.Linear(input_dim + n_btn, 256),
                nn.GELU(),
                nn.Linear(256, self.num_main_classes),
            )
            self.c_stick_head = nn.Sequential(
                nn.Linear(input_dim + n_btn, 128),
                nn.GELU(),
                nn.Linear(128, n_c),
            )
        else:
            self.button_head = None
            self.button_combo_head = None
            self.main_logits = nn.Linear(input_dim, self.num_main_classes)
            self.cstick_logits = nn.Linear(input_dim, n_c)
            self.button_logits = nn.Linear(input_dim, n_btn)

    def predict_buttons(self, h: torch.Tensor) -> torch.Tensor:
        if self.autoregressive:
            if self.categorical_buttons and self.button_combo_head is not None:
                return self.button_combo_head(h)
            assert self.button_head is not None
            return self.button_head(h)
        return self.button_logits(h)

    def predict_sticks(self, h: torch.Tensor, btn_cond: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.autoregressive:
            if btn_cond is None:
                b_out = self.predict_buttons(h)
                if self.categorical_buttons:
                    combo_idx = b_out.argmax(dim=-1)
                    btn_cond = self.combo_table[combo_idx].to(dtype=h.dtype)
                else:
                    btn_cond = (torch.sigmoid(b_out) >= 0.5).to(dtype=h.dtype)
            else:
                btn_cond = btn_cond.to(dtype=h.dtype)
            h_cond = torch.cat([h, btn_cond], dim=-1)
            return self.main_stick_head(h_cond), self.c_stick_head(h_cond)
        return self.main_logits(h), self.cstick_logits(h)

    def forward(
        self,
        h: torch.Tensor,
        target_buttons: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.autoregressive:
            button_logits = self.predict_buttons(h)
            if target_buttons is not None:
                btn_cond = target_buttons.to(dtype=h.dtype)
            elif self.categorical_buttons:
                combo_idx = button_logits.argmax(dim=-1)
                btn_cond = self.combo_table[combo_idx].to(dtype=h.dtype)
            else:
                btn_cond = (torch.sigmoid(button_logits) >= 0.5).to(dtype=h.dtype)
            main_logits, cstick_logits = self.predict_sticks(h, btn_cond)
            return {
                "main_logits": main_logits,
                "cstick_logits": cstick_logits,
                "button_logits": button_logits,
            }
        return {
            "main_logits": self.main_logits(h),
            "cstick_logits": self.cstick_logits(h),
            "button_logits": self.button_logits(h),
        }


class MeleeBCModel(nn.Module):
    """End-to-end BC model composing FrameEncoder, swappable trunk, and ControllerHead."""

    def __init__(self, encoder: FrameEncoder, trunk: nn.Module, head: ControllerHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.trunk = trunk
        self.head = head

    def encode_and_trunk(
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
        return_hidden: bool = False,
        return_seq: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(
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
        )
        if isinstance(self.trunk, GRUTrunk):
            return self.trunk(encoded, hx=hx, return_hidden=return_hidden, return_seq=return_seq)
        return self.trunk(encoded)

    def forward(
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
        target_buttons: Optional[torch.Tensor] = None,
        hx: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        return_seq: bool = False,
    ) -> Dict[str, torch.Tensor] | Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        trunk_out = self.encode_and_trunk(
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
            return_hidden=return_hidden,
            return_seq=return_seq,
        )
        if isinstance(self.trunk, GRUTrunk) and return_hidden:
            feat, h_n = trunk_out  # type: ignore[misc]
            return self.head(feat, target_buttons=target_buttons), h_n
        return self.head(trunk_out, target_buttons=target_buttons)  # type: ignore[arg-type]


def build_model(config: Dict[str, Any]) -> MeleeBCModel:
    mcfg = config["model"]
    cont_dim = int(mcfg.get("cont_dim", CONT_DIM_V1))
    num_main = int(mcfg.get("num_main_classes", len(MAIN_STICK_CENTROIDS_V1)))
    opp_char_vocab = int(mcfg.get("opp_char_vocab", 0))
    opp_char_emb_dim = int(mcfg.get("opp_char_emb_dim", 8))
    self_char_vocab = int(mcfg.get("self_char_vocab", 0))
    self_char_emb_dim = int(mcfg.get("self_char_emb_dim", 8))
    use_prev_action = bool(mcfg.get("use_prev_action", False))
    prev_action_dropout = float(mcfg.get("prev_action_dropout", 0.4))
    prev_action_span_min = int(mcfg.get("prev_action_span_min", 4))
    prev_action_span_max = int(mcfg.get("prev_action_span_max", 16))
    autoregressive = bool(mcfg.get("autoregressive_head", False))
    categorical_buttons = bool(mcfg.get("categorical_buttons", False))
    proj_dim = int(mcfg.get("proj_dim", 0))

    encoder = FrameEncoder(
        cont_dim=cont_dim,
        self_action_vocab=int(mcfg["self_action_vocab"]),
        self_action_emb_dim=int(mcfg["self_action_emb_dim"]),
        opp_action_vocab=int(mcfg["opp_action_vocab"]),
        opp_action_emb_dim=int(mcfg["opp_action_emb_dim"]),
        stage_vocab=int(mcfg["stage_vocab"]),
        stage_emb_dim=int(mcfg["stage_emb_dim"]),
        opp_char_vocab=opp_char_vocab,
        opp_char_emb_dim=opp_char_emb_dim,
        self_char_vocab=self_char_vocab,
        self_char_emb_dim=self_char_emb_dim,
        use_prev_action=use_prev_action,
        num_main_classes=num_main,
        prev_action_dropout=prev_action_dropout,
        prev_action_span_min=prev_action_span_min,
        prev_action_span_max=prev_action_span_max,
        proj_dim=proj_dim,
    )
    trunk_type = str(mcfg.get("trunk", "mlp")).lower()
    dropout = float(mcfg.get("dropout", 0.1))
    context_frames = int(mcfg["context_frames"])
    hidden_dim = int(mcfg.get("hidden_dim", 256))
    num_layers = int(mcfg.get("gru_layers", 2))

    if trunk_type == "mlp":
        trunk: nn.Module = MLPTrunk(
            frame_dim=encoder.output_dim,
            context_frames=context_frames,
            dropout=dropout,
        )
    elif trunk_type == "gru":
        trunk = GRUTrunk(
            frame_dim=encoder.output_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unsupported trunk type: {trunk_type!r}")

    head = ControllerHead(
        input_dim=getattr(trunk, "output_dim", hidden_dim),
        num_main_classes=num_main,
        autoregressive=autoregressive,
        categorical_buttons=categorical_buttons,
    )
    return MeleeBCModel(encoder=encoder, trunk=trunk, head=head)
