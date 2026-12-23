"""Weak IC50 supervision head (GRAM-DTI Eq. 6): 3-class weighted
cross-entropy over discretized activity (effective / medium / ineffective),
applied only to pairs with a valid IC50 annotation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class IC50Classifier(nn.Module):
    def __init__(self, dim_per_modality: int, num_modalities: int = 4, num_classes: int = 3, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_per_modality * num_modalities, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        return self.net(fused)


def ic50_loss(logits: torch.Tensor, labels: torch.Tensor, class_weights: torch.Tensor | None = None) -> torch.Tensor:
    """logits: (B, C). labels: (B,) with -1 for "no IC50 annotation" (masked out)."""
    valid = labels >= 0
    if valid.sum() == 0:
        return logits.new_zeros(())
    return F.cross_entropy(logits[valid], labels[valid], weight=class_weights)


def compute_class_weights(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """w_c = N_total / (C * N_c), Eq. 6 of GRAM-DTI. labels may include -1 (ignored)."""
    valid = labels[labels >= 0]
    counts = torch.bincount(valid, minlength=num_classes).float().clamp_min(1.0)
    n_total = counts.sum()
    return n_total / (num_classes * counts)
