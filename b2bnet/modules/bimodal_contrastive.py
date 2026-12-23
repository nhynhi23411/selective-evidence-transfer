"""CLIP-style SMILES<->protein contrastive loss (GRAM-DTI L_bi)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def bimodal_contrastive_loss(f_smiles: torch.Tensor, f_protein: torch.Tensor,
                              temperature: float = 0.07) -> torch.Tensor:
    """L_bi = 1/2 (L_sp + L_ps), standard symmetric CLIP loss."""
    s = F.normalize(f_smiles, dim=-1)
    p = F.normalize(f_protein, dim=-1)
    logits = (s @ p.t()) / temperature  # (B, B)
    targets = torch.arange(s.size(0), device=s.device)
    loss_sp = F.cross_entropy(logits, targets)
    loss_ps = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_sp + loss_ps)
