"""Tang 2 -- Cell-line Response (DeepSADR core, Muc 4.3).

One DeepSADRCore is trained per (drug, cell-line-profile) sample: BRICS
fragment embeddings + pathway-cluster embeddings -> node features (initial
values coming from BRIDGE(.), Tier 1) -> bilinear interaction graph -> SGAE
-> Adaptive Readout -> Predictor. Because each sample's interaction graph has
a different node count (different #fragments / #pathway-clusters), graphs
are processed one at a time and only the resulting fixed-size pooled vectors
are batched for the predictor + loss -- this mirrors how DeepSADR's own
reference implementation handles variable-size per-sample graphs.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from ..modules.predictor import Predictor
from ..modules.readout_variants import build_readout
from ..modules.subsequence_interaction import SubsequenceInteractionGraph, kl_divergence


class DeepSADRCore(nn.Module):
    def __init__(self, node_dim: int = 128, hidden_dim: int = 128, latent_dim: int = 128,
                 threshold: float = 0.3, ar_encoder_layers: int = 2, ar_decoder_sabs: int = 1,
                 dropout: float = 0.1, readout_mode: str = "adaptive"):
        super().__init__()
        self.interaction = SubsequenceInteractionGraph(
            drug_dim=node_dim, gene_dim=node_dim, hidden_dim=hidden_dim, latent_dim=latent_dim,
            threshold=threshold, dropout=dropout,
        )
        self.readout_mode = readout_mode
        self.readout, self.readout_dim = build_readout(
            readout_mode, latent_dim, ar_encoder_layers, ar_decoder_sabs, dropout
        )
        self.predictor = Predictor(self.readout_dim)
        self.latent_dim = latent_dim

    def forward_graph(self, drug_feats: torch.Tensor, gene_feats: torch.Tensor):
        """One sample -> (readout_vector (1,D), kl_term (scalar), interaction_dict)."""
        out = self.interaction(drug_feats, gene_feats)
        z = out["z"].unsqueeze(0)  # (1, N, D) -- batch of 1 graph for AdaptiveReadout
        pooled = self.readout(z)  # (1, D)
        kl = kl_divergence(out["mu"], out["logvar"])
        return pooled, kl, out

    def forward_batch(self, drug_feats_list: List[torch.Tensor], gene_feats_list: List[torch.Tensor]):
        """List of B samples (variable node counts) -> predictions (B,), mean KL (scalar)."""
        out = self.interaction.forward_padded(drug_feats_list, gene_feats_list)
        valid = out["node_mask"]
        pooled = self.readout(out["z"], key_padding_mask=~valid)
        pred = self.predictor(pooled)
        kl_element = -0.5 * (1 + out["logvar"] - out["mu"].pow(2) - out["logvar"].exp())
        mean_kl = (kl_element * valid.unsqueeze(-1)).sum() / (valid.sum() * kl_element.size(-1)).clamp_min(1)
        return pred, mean_kl, pooled


def tier2_loss(pred: torch.Tensor, target: torch.Tensor, kl: torch.Tensor,
               response_loss: str = "mse", kl_weight: float = 1.0) -> torch.Tensor:
    """L_T2 = MSE(P1(Z_pre), Y_c) + KL[q(Z|X,A) || p(Z)], standard VGAE ELBO
    regularizer (Kipf & Welling, 2016), matching Muc 4.3 / DeepSADR Eq. 18's
    intent but with the sign corrected.

    CORRECTION LOGGED: this was initially transcribed as "MSE - KL" (literal
    minus, per the proposal doc's Eq. 18 notation). On a real training run
    (2026-08-19, Tier-2 real data, 13,282 rows) that literal minus-KL
    objective was confirmed to diverge -- it rewards *larger* KL divergence
    from the prior, so the optimizer drives logvar and mu without bound;
    clamping logvar alone (an earlier mitigation attempt) only delayed the
    blowup by a few hundred steps before mu diverged instead, producing
    L_T2=-11,965,251 in epoch 1 and NaN by epoch 2. Standard ELBO convention
    (loss = -log p(x|z) + KL[q||p], i.e. MSE + KL here) is what essentially
    every published VGAE implementation actually uses and is numerically
    stable by construction (KL is non-negative, so it can only push the loss
    up, never down without bound). Almost certainly what the paper intends;
    the minus-sign in the proposal doc's transcription was the bug, not this
    fix. logvar clamping (subsequence_interaction.py) is kept as a second,
    now-redundant-but-harmless safety net.
    """
    if response_loss == "bce":
        supervised = torch.nn.functional.binary_cross_entropy_with_logits(pred, target)
    elif response_loss == "mse":
        supervised = torch.nn.functional.mse_loss(pred, target)
    else:
        raise ValueError(f"unknown response_loss={response_loss!r}; expected 'mse' or 'bce'")
    return supervised + kl_weight * kl
