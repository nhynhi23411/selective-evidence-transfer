"""Gramian volume-based multimodal alignment loss (GRAM-DTI Eq. 1-3;
Cicchetti et al., 2024).

Given L2-normalized embeddings for M modalities, the Gramian volume is
sqrt(det(G)) where G_ij = <f_i, f_j>. Smaller volume => tighter alignment.
The contrastive loss casts alignment as: for an anchor modality, the true
combination of the other modalities should span a smaller volume with it
than any mismatched (permuted) combination in the batch.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F


def _gram_volume(embeddings: List[torch.Tensor]) -> torch.Tensor:
    """embeddings: list of M tensors, each (B, D), L2-normalized.
    Returns (B,) volume = sqrt(det(G)) per batch element, G in R^{MxM}.
    """
    stacked = torch.stack(embeddings, dim=1)  # (B, M, D)
    gram = torch.einsum("bmd,bnd->bmn", stacked, stacked)  # (B, M, M)
    # numerical floor: Gram matrices of near-duplicate rows can be near-singular
    eye = torch.eye(gram.size(-1), device=gram.device, dtype=gram.dtype) * 1e-6
    det = torch.linalg.det(gram + eye).clamp_min(0.0)
    return det.sqrt()


def gramian_volume_loss(mod_embeddings: List[torch.Tensor], anchor_idx: int = 0,
                         temperature: float = 0.1) -> torch.Tensor:
    """Volume-based contrastive loss (Eq. 2), symmetrized (Eq. 3).

    mod_embeddings: list of M tensors (B, D) for modalities in a fixed order,
        e.g. [smiles, text, hta, protein]. Each is L2-normalized here.
    anchor_idx: which modality is permuted to build negatives (Eq. 2 example
        anchors on SMILES; GRAM-DTI adds the reverse direction for symmetry,
        which we implement by calling this function twice with different
        anchor_idx and averaging -- see combined_gramian_loss below).
    """
    B = mod_embeddings[0].size(0)
    embs = [F.normalize(e, dim=-1) for e in mod_embeddings]
    others = [e for i, e in enumerate(embs) if i != anchor_idx]
    anchor = embs[anchor_idx]

    # positive volume: anchor[i] with others[i] (all i-th elements aligned)
    pos_vol = _gram_volume([anchor] + others)  # (B,)

    # negative volumes: anchor[i] with others permuted to j != i (batch negatives)
    # build full (B, B) volume matrix where row i uses anchor[i], col j uses others[j]
    # NOTE: reference implementation, O(B) determinant batches (readable, matches
    # the paper's formula 1:1). For large training batches (paper uses B~256+),
    # replace the python loop with a single batched (B, B, M, M) det call.
    device = anchor.device
    neg_vols = torch.zeros(B, B, device=device)
    for j in range(B):
        others_j = [o[j : j + 1].expand(B, -1) for o in others]
        neg_vols[:, j] = _gram_volume([anchor] + others_j)

    logits = -neg_vols / temperature  # smaller volume -> larger logit (more aligned)
    targets = torch.arange(B, device=device)
    loss = F.cross_entropy(logits, targets)
    return loss


def combined_gramian_loss(mod_embeddings: List[torch.Tensor], temperature: float = 0.1) -> torch.Tensor:
    """L_vol = 1/2 (L_vol(anchor=0) + L_vol(anchor=reverse)), matching Eq. 3.
    We anchor once on modality 0 (SMILES) and once on the last modality
    (protein) as the two symmetric directions.
    """
    fwd = gramian_volume_loss(mod_embeddings, anchor_idx=0, temperature=temperature)
    bwd = gramian_volume_loss(mod_embeddings, anchor_idx=len(mod_embeddings) - 1, temperature=temperature)
    return 0.5 * (fwd + bwd)
