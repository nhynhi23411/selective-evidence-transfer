"""Lightweight trainable projectors F_m: raw frozen-encoder space -> shared dim.

GRAM-DTI freezes the big encoders and only trains these small projectors
during Tier-1 pretraining (Sec 4 "Pre-training"). One projector per modality.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Projector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int | None = None, dropout: float = 0.1):
        super().__init__()
        hidden = hidden or max(out_dim, in_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModalityProjectors(nn.Module):
    """One Projector per modality name, sharing a common output dim."""

    def __init__(self, in_dims: dict[str, int], out_dim: int):
        super().__init__()
        self.out_dim = out_dim
        self.projectors = nn.ModuleDict({name: Projector(d, out_dim) for name, d in in_dims.items()})

    def forward(self, raw_embeddings: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: self.projectors[name](x) for name, x in raw_embeddings.items()}
