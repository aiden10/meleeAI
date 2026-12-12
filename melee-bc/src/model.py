"""Modular BC architecture: FrameEncoder + swappable Trunk (MLP / GRU) + ControllerHead."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.constants import BUTTON_NAMES, CONT_DIM, CSTICK_CENTROIDS, MAIN_STICK_CENTROIDS


class FrameEncoder(nn.Module):
    """Embeds categorical IDs and concatenates with continuous features -> (B, L, 77)."""

    def __init__(
        self,
        cont_dim: int = CONT_DIM,
        self_action_vocab: int = 400,
        self_action_emb_dim: int = 32,
        opp_action_vocab: int = 342,
        opp_action_emb_dim: int = 16,
        stage_vocab: int = 5,
        stage_emb_dim: int = 4,
    ) -> None:
        super().__init__()
        self.self_action_emb = nn.Embedding(self_action_vocab, self_action_emb_dim)
        self.opp_action_emb = nn.Embedding(opp_action_vocab, opp_action_emb_dim)
        self.stage_emb = nn.Embedding(stage_vocab, stage_emb_dim)
        self.output_dim = cont_dim + self_action_emb_dim + opp_action_emb_dim + stage_emb_dim

    def forward(
        self,
        cont: torch.Tensor,
        self_action: torch.Tensor,
        opp_action: torch.Tensor,
        stage_idx: torch.Tensor,
    ) -> torch.Tensor:
        sa = self.self_action_emb(self_action)
        oa = self.opp_action_emb(opp_action)
        st = self.stage_emb(stage_idx)
        return torch.cat([cont, sa, oa, st], dim=-1)


class MLPTrunk(nn.Module):
    """v1 concatenated-frame MLP trunk: (B, K, 77) -> (B, 256)."""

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
    """v2 swappable GRU trunk: supports sequence-to-sequence training and live hidden-state carryover."""

    def __init__(
        self,
        frame_dim: int = 77,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.output_dim = hidden_dim
        self.gru = nn.GRU(
            input_size=frame_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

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
    """Multi-discrete prediction head: 17 main stick, 5 c-stick, 5 binary buttons."""

    def __init__(self, input_dim: int = 256) -> None:
        super().__init__()
        self.main_logits = nn.Linear(input_dim, len(MAIN_STICK_CENTROIDS))
        self.cstick_logits = nn.Linear(input_dim, len(CSTICK_CENTROIDS))
        self.button_logits = nn.Linear(input_dim, len(BUTTON_NAMES))

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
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

    def forward(
        self,
        cont: torch.Tensor,
        self_action: torch.Tensor,
        opp_action: torch.Tensor,
        stage_idx: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        return_seq: bool = False,
    ) -> Dict[str, torch.Tensor] | Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        encoded = self.encoder(cont, self_action, opp_action, stage_idx)
        if isinstance(self.trunk, GRUTrunk):
            trunk_out = self.trunk(encoded, hx=hx, return_hidden=return_hidden, return_seq=return_seq)
            if return_hidden:
                feat, h_n = trunk_out  # type: ignore[misc]
                return self.head(feat), h_n
            return self.head(trunk_out)  # type: ignore[arg-type]

        feat = self.trunk(encoded)
        return self.head(feat)


def build_model(config: Dict[str, Any]) -> MeleeBCModel:
    mcfg = config["model"]
    encoder = FrameEncoder(
        cont_dim=CONT_DIM,
        self_action_vocab=int(mcfg["self_action_vocab"]),
        self_action_emb_dim=int(mcfg["self_action_emb_dim"]),
        opp_action_vocab=int(mcfg["opp_action_vocab"]),
        opp_action_emb_dim=int(mcfg["opp_action_emb_dim"]),
        stage_vocab=int(mcfg["stage_vocab"]),
        stage_emb_dim=int(mcfg["stage_emb_dim"]),
    )
    trunk_type = str(mcfg.get("trunk", "mlp")).lower()
    dropout = float(mcfg.get("dropout", 0.1))
    context_frames = int(mcfg["context_frames"])

    if trunk_type == "mlp":
        trunk: nn.Module = MLPTrunk(
            frame_dim=encoder.output_dim,
            context_frames=context_frames,
            dropout=dropout,
        )
    elif trunk_type == "gru":
        trunk = GRUTrunk(
            frame_dim=encoder.output_dim,
            hidden_dim=256,
            num_layers=2,
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unsupported trunk type: {trunk_type!r}")

    head = ControllerHead(input_dim=getattr(trunk, "output_dim", 256))
    return MeleeBCModel(encoder=encoder, trunk=trunk, head=head)
