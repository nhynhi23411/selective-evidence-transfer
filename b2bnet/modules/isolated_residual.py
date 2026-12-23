"""Logit-level evidence adapter with an exact no-transfer fallback.

The target-only predictor is trained first and frozen.  This adapter is then
trained only on evidence-supported training drugs.  Its output is added to the
frozen base logit only when evidence is both supported and inside the audited
reliability region.  Unsupported or abstained samples therefore remain exactly
equal to the base model by construction, rather than merely being encouraged
to stay close through a loss term.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class IsolatedEvidenceResidual(nn.Module):
    def __init__(self, dim: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        # sample, evidence, drug, |sample-evidence|, coverage fraction/density
        self.network = nn.Sequential(
            nn.Linear(dim * 4 + 2, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # Stage two starts exactly at the frozen zero-evidence predictor.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def summarize(
        self,
        sample_features: torch.Tensor,
        evidence_features: torch.Tensor,
        drug_features: torch.Tensor,
        coverage: torch.Tensor,
    ) -> torch.Tensor:
        if sample_features.ndim != 2 or evidence_features.shape != sample_features.shape:
            raise ValueError("sample and evidence features must have matching (K,D) shapes")
        coverage = coverage.to(sample_features).reshape(-1).clamp(0.0, 1.0)
        if coverage.numel() != sample_features.size(0):
            raise ValueError("coverage length must equal the pathway count")
        weights = coverage.unsqueeze(-1)
        density = coverage.sum()
        denom = density.clamp_min(1.0)
        sample_summary = sample_features.mean(dim=0)
        evidence_summary = (evidence_features * weights).sum(dim=0) / denom
        disagreement = ((sample_features - evidence_features).abs() * weights).sum(dim=0) / denom
        if drug_features.ndim == 2 and drug_features.size(0) > 0:
            drug_summary = drug_features.mean(dim=0)
        else:
            drug_summary = sample_summary.new_zeros(sample_summary.shape)
        coverage_stats = torch.stack([
            density / max(float(coverage.numel()), 1.0),
            torch.log1p(density) / torch.log1p(coverage.new_tensor(float(coverage.numel()))),
        ])
        return torch.cat([
            sample_summary, evidence_summary, drug_summary, disagreement,
            coverage_stats,
        ])

    def forward(
        self,
        sample_features: torch.Tensor,
        evidence_features: torch.Tensor,
        drug_features: torch.Tensor,
        coverage: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(self.summarize(
            sample_features, evidence_features, drug_features, coverage
        )).squeeze(-1)


def apply_isolated_residual(
    base_logits: torch.Tensor,
    residual_logits: torch.Tensor,
    active_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply residuals only on explicitly reliable evidence samples.

    The returned applied residual is exactly zero for inactive samples.  This
    hard mask is the safety invariant tested by the scaffold protocol.
    """
    if base_logits.shape != residual_logits.shape:
        raise ValueError("base and residual logits must have identical shapes")
    active_mask = active_mask.to(device=base_logits.device, dtype=torch.bool)
    if active_mask.shape != base_logits.shape:
        raise ValueError("active_mask must have the same shape as logits")
    applied = torch.where(active_mask, residual_logits.to(base_logits), torch.zeros_like(base_logits))
    return base_logits + applied, applied
