"""Tang 3 -- Patient Response fine-tuning (DeepSADR Sec 3.7 "Fine-tuning",
Eq. 19; de cuong Muc 4.4).

Freeze the pretrained Tier-2 core (interaction graph + SGAE + its Adaptive
Readout). Build a *trainable copy* of the Adaptive Readout (+ a fresh
Predictor P2), initialized from the frozen Tier-2 weights. For a patient
sample, the SGAE-encoded node embeddings Z are identical for both paths
(SGAE itself is frozen); only the AR head differs:

    Z_fine = trainable_AR(Z)        -- updated during fine-tuning
    Z_pre  = frozen_AR(Z)           -- exactly the pretrained Tier-2 AR, frozen
    pred   = P2(concat(Z_fine, Z_pre))

This "feature enhancement" trick is what lets a handful of patient samples
fine-tune without catastrophically forgetting the cell-line-pretrained
representation.
"""
from __future__ import annotations

import copy
from typing import List

import torch
import torch.nn as nn

from ..modules.predictor import Predictor
from ..modules.readout_variants import build_readout
from .tier2_model import DeepSADRCore


class PatientFineTuneModel(nn.Module):
    def __init__(self, pretrained_core: DeepSADRCore, ar_encoder_layers: int = 2,
                 ar_decoder_sabs: int = 1, dropout: float = 0.1):
        super().__init__()
        self.interaction = pretrained_core.interaction
        for p in self.interaction.parameters():
            p.requires_grad = False

        self.frozen_readout = copy.deepcopy(pretrained_core.readout)
        for p in self.frozen_readout.parameters():
            p.requires_grad = False
        self.frozen_readout.eval()

        self.trainable_readout, readout_dim = build_readout(
            pretrained_core.readout_mode, pretrained_core.latent_dim,
            ar_encoder_layers, ar_decoder_sabs, dropout,
        )
        self.trainable_readout.load_state_dict(pretrained_core.readout.state_dict())

        self.predictor = Predictor(readout_dim * 2)

    def forward_graph(self, drug_feats: torch.Tensor, gene_feats: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.interaction(drug_feats, gene_feats)
        z = out["z"].unsqueeze(0)  # (1, N, D)
        z_fine = self.trainable_readout(z)  # (1, D), grad-enabled
        with torch.no_grad():
            z_pre = self.frozen_readout(z)  # (1, D)
        return torch.cat([z_fine, z_pre], dim=-1).squeeze(0)  # (2D,)

    def forward_batch(self, drug_feats_list: List[torch.Tensor], gene_feats_list: List[torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            out = self.interaction.forward_padded(drug_feats_list, gene_feats_list)
        z = out["z"]
        padding_mask = ~out["node_mask"]
        z_fine = self.trainable_readout(z, key_padding_mask=padding_mask)
        with torch.no_grad():
            z_pre = self.frozen_readout(z, key_padding_mask=padding_mask)
        feats = torch.cat([z_fine, z_pre], dim=-1)
        return self.predictor(feats)

    def train(self, mode: bool = True):
        super().train(mode)
        self.interaction.eval()
        self.frozen_readout.eval()
        return self


def tier3_loss(pred: torch.Tensor, target: torch.Tensor, response_loss: str = "mse") -> torch.Tensor:
    """L_T3 = MSE(P2([Z_fine || Z_pre]), Y_p), Muc 4.4."""
    if response_loss == "bce":
        return torch.nn.functional.binary_cross_entropy_with_logits(pred, target)
    if response_loss == "mse":
        return torch.nn.functional.mse_loss(pred, target)
    raise ValueError(f"unknown response_loss={response_loss!r}; expected 'mse' or 'bce'")
