"""Training-only corruption classifier for evidence reliability calibration."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class EvidenceReliabilityEstimator(nn.Module):
    """Estimate whether a pathway-evidence object resembles clean training evidence."""

    def __init__(self, dim: int, num_pathways: int, hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_pathways = num_pathways
        self.classifier = nn.Sequential(
            nn.Linear(num_pathways * 2 + 4, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def summarize(self, evidence: torch.Tensor, coverage: torch.Tensor) -> torch.Tensor:
        coverage = coverage.to(evidence).reshape(-1).clamp(0.0, 1.0)
        norms = evidence.norm(dim=-1) / math.sqrt(self.dim)
        masked = norms * coverage
        density = coverage.sum()
        denominator = density.clamp_min(1.0)
        mean = masked.sum() / denominator
        variance = (((norms - mean) ** 2) * coverage).sum() / denominator
        maximum = torch.where(coverage > 0, norms, norms.new_full(norms.shape, -1e9)).max()
        maximum = torch.where(density > 0, maximum, maximum.new_zeros(()))
        stats = torch.stack([density / self.num_pathways, mean, variance.sqrt(), maximum])
        return torch.cat([coverage, masked, stats], dim=0)

    def forward(self, evidence: torch.Tensor, coverage: torch.Tensor):
        logit = self.classifier(self.summarize(evidence, coverage)).squeeze(-1)
        return logit, torch.sigmoid(logit)
