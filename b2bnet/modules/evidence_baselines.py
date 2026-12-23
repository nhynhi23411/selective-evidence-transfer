"""Standard evidence-fusion controls for reliability-aware transfer experiments."""
from __future__ import annotations

import torch
import torch.nn as nn


def _drug_context(sample: torch.Tensor, drug: torch.Tensor) -> torch.Tensor:
    if drug.ndim != 2 or drug.size(0) == 0:
        return torch.zeros_like(sample)
    return drug.mean(dim=0, keepdim=True).expand(sample.size(0), -1)


class EvidenceConcatBridge(nn.Module):
    """Unconstrained per-pathway concat/MLP fusion with a matched output width."""

    def __init__(self, dim: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(dim * 3 + 1, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, sample: torch.Tensor, evidence: torch.Tensor,
                drug: torch.Tensor, coverage: torch.Tensor | None = None):
        if coverage is None:
            coverage = sample.new_ones(sample.size(0), 1)
        else:
            coverage = coverage.to(sample).reshape(-1, 1).clamp(0.0, 1.0)
        masked_evidence = evidence * coverage
        out = self.fusion(torch.cat([
            sample, masked_evidence, _drug_context(sample, drug), coverage,
        ], dim=-1))
        return out, None


class EvidenceCrossAttentionBridge(nn.Module):
    """Standard sample-to-evidence cross-attention without an explicit reliability gate."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.attention = nn.MultiheadAttention(
            dim, num_heads=num_heads, dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, sample: torch.Tensor, evidence: torch.Tensor,
                drug: torch.Tensor, coverage: torch.Tensor | None = None):
        del drug  # standard cross-attention intentionally has no reliability side channel
        if coverage is None:
            available = torch.ones(sample.size(0), dtype=torch.bool, device=sample.device)
        else:
            available = coverage.to(sample.device).reshape(-1) > 0
        if not bool(available.any()):
            return sample, None
        attended, _ = self.attention(
            sample.unsqueeze(0), evidence.unsqueeze(0), evidence.unsqueeze(0),
            key_padding_mask=(~available).unsqueeze(0), need_weights=False,
        )
        return self.norm(sample + attended.squeeze(0)), None
