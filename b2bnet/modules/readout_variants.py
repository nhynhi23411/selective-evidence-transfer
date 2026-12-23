"""Readout ablations for diagnosing AdaptiveReadout collapse."""
from __future__ import annotations

import torch
import torch.nn as nn

from .set_transformer import AdaptiveReadout


class MaskedMeanReadout(nn.Module):
    """Parameter-free masked mean over graph nodes."""

    def __init__(self, dim: int):
        super().__init__()
        self.out_dim = dim

    def forward(self, z: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        if key_padding_mask is None:
            return z.mean(dim=1)
        valid = (~key_padding_mask).unsqueeze(-1).to(z)
        return (z * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


class AdaptiveMeanConcatReadout(nn.Module):
    """Preserve both learned attention pooling and an explicit mean fallback."""

    def __init__(self, dim: int, num_encoder_layers: int, num_decoder_sabs: int,
                 dropout: float):
        super().__init__()
        self.adaptive = AdaptiveReadout(
            dim, num_encoder_layers=num_encoder_layers,
            num_decoder_sabs=num_decoder_sabs, dropout=dropout,
        )
        self.mean = MaskedMeanReadout(dim)
        self.out_dim = dim * 2

    def forward(self, z: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        return torch.cat([
            self.adaptive(z, key_padding_mask=key_padding_mask),
            self.mean(z, key_padding_mask=key_padding_mask),
        ], dim=-1)


def build_readout(mode: str, dim: int, num_encoder_layers: int,
                  num_decoder_sabs: int, dropout: float) -> tuple[nn.Module, int]:
    if mode == "adaptive":
        module = AdaptiveReadout(
            dim, num_encoder_layers=num_encoder_layers,
            num_decoder_sabs=num_decoder_sabs, dropout=dropout,
        )
        return module, dim
    if mode == "masked_mean":
        module = MaskedMeanReadout(dim)
        return module, dim
    if mode == "adaptive_mean_concat":
        module = AdaptiveMeanConcatReadout(
            dim, num_encoder_layers=num_encoder_layers,
            num_decoder_sabs=num_decoder_sabs, dropout=dropout,
        )
        return module, dim * 2
    raise ValueError(
        f"unknown readout_mode={mode!r}; expected adaptive, masked_mean, or adaptive_mean_concat"
    )
