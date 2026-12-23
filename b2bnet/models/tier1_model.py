"""Tang 1 -- Binding Pretraining (de cuong Muc 4.2).

Base: GRAM-DTI's 4-modality frozen-encoder + trainable-projector setup,
aligned with Gramian volume loss + adaptive modality dropout + weak IC50
supervision + SMILES-protein bimodal contrastive loss.

Extension proposed in the doc ("Mo rong de xuat", Muc 4.2): in addition to
the global pooled embedding used for pretraining losses, also expose
fragment-level drug embeddings (via BRICS) and domain-level protein
embeddings (via residue-range domain annotations, e.g. Pfam/InterPro) --
these do NOT change L_T1, they only add a second output resolution that
Tier 2's BRIDGE(.) consumes (Muc 4.3).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..modules.bimodal_contrastive import bimodal_contrastive_loss
from ..modules.brics_decompose import brics_decompose
from ..modules.encoders import BaseFrozenEncoder
from ..modules.gramian import combined_gramian_loss
from ..modules.ic50_head import IC50Classifier, compute_class_weights, ic50_loss
from ..modules.modality_dropout import AdaptiveModalityDropout
from ..modules.projectors import ModalityProjectors

MODALITIES = ["smiles", "text", "hta", "protein"]


class Tier1Model(nn.Module):
    def __init__(self, encoders: Dict[str, BaseFrozenEncoder], shared_dim: int = 128,
                 use_modality_dropout: bool = True, dropout_kwargs: Optional[dict] = None):
        super().__init__()
        assert set(encoders.keys()) == set(MODALITIES), f"need encoders for {MODALITIES}"
        self.encoders = nn.ModuleDict(encoders)
        in_dims = {m: encoders[m].out_dim for m in MODALITIES}
        self.projectors = ModalityProjectors(in_dims, shared_dim)
        self.ic50_head = IC50Classifier(shared_dim, num_modalities=4)
        self.shared_dim = shared_dim
        self.modality_dropout = (
            AdaptiveModalityDropout(MODALITIES, **(dropout_kwargs or {})) if use_modality_dropout else None
        )

    # ---- global pooled embeddings (for pretraining losses) -----------------
    def encode_global(self, batch: Dict[str, List[str]]) -> Dict[str, torch.Tensor]:
        raw = {}
        for m in MODALITIES:
            pooled, _, _ = self.encoders[m](batch[m])
            raw[m] = pooled
        return self.projectors(raw)

    def compute_losses(self, batch: Dict[str, List[str]], ic50_labels: torch.Tensor,
                        lambda1: float = 1.0, lambda2: float = 1.0, lambda3: float = 1.0,
                        gramian_temperature: float = 0.1) -> Dict[str, torch.Tensor]:
        embeds = self.encode_global(batch)
        for e in embeds.values():
            e.requires_grad_(True)

        l_bi = bimodal_contrastive_loss(embeds["smiles"], embeds["protein"])
        fused = torch.cat([embeds[m] for m in MODALITIES], dim=-1)
        ic50_logits = self.ic50_head(fused)
        class_w = compute_class_weights(ic50_labels, num_classes=3).to(fused.device)
        l_ic50 = ic50_loss(ic50_logits, ic50_labels, class_weights=class_w)

        aux_loss = lambda2 * l_bi + lambda3 * l_ic50
        dropped: Optional[str] = None
        if self.modality_dropout is not None:
            self.modality_dropout.update(embeds, aux_loss)
            dropped = self.modality_dropout.sample_drop()

        vol_inputs = [embeds[m] for m in MODALITIES if m != dropped] if dropped else [embeds[m] for m in MODALITIES]
        if len(vol_inputs) < 3:
            vol_inputs = [embeds[m] for m in MODALITIES]  # never drop below 3-way volume
        l_vol = combined_gramian_loss(vol_inputs, temperature=gramian_temperature) if len(vol_inputs) >= 3 else \
            fused.new_zeros(())

        total = lambda1 * l_vol + lambda2 * l_bi + lambda3 * l_ic50
        return {"total": total, "l_vol": l_vol, "l_bi": l_bi, "l_ic50": l_ic50, "dropped_modality": dropped}

    # ---- fragment / domain level embeddings (for Tier-2 BRIDGE) -----------
    @torch.no_grad()
    def encode_drug_fragments(self, smiles: str) -> torch.Tensor:
        """z_drug = {z_drug,1, ..., z_drug,n}, Muc 4.2 Eq. after (2)."""
        frags = brics_decompose(smiles)
        pooled, _, _ = self.encoders["smiles"](frags)
        return self.projectors.projectors["smiles"](pooled)  # (n_frags, shared_dim)

    @torch.no_grad()
    def encode_protein_domains(self, sequence: str, domain_regions: List[Tuple[int, int]]) -> torch.Tensor:
        """z_target = {z_target,1, ..., z_target,m}: pool ESM-2 token embeddings
        over each (start, end) residue range from Pfam/InterPro annotation.
        Falls back to a single whole-sequence embedding if no domains given.
        """
        _, tokens, mask = self.encoders["protein"]([sequence])
        tokens, mask = tokens[0], mask[0]  # (L, D), (L,)
        if not domain_regions:
            denom = mask.sum().clamp_min(1)
            pooled = (tokens * mask.unsqueeze(-1)).sum(0, keepdim=True) / denom
            return self.projectors.projectors["protein"](pooled)

        domain_embeds = []
        for start, end in domain_regions:
            start, end = max(0, start), min(tokens.size(0), end)
            if end <= start:
                continue
            seg = tokens[start:end]
            seg_mask = mask[start:end]
            denom = seg_mask.sum().clamp_min(1)
            domain_embeds.append((seg * seg_mask.unsqueeze(-1)).sum(0) / denom)
        if not domain_embeds:
            denom = mask.sum().clamp_min(1)
            domain_embeds = [(tokens * mask.unsqueeze(-1)).sum(0) / denom]
        stacked = torch.stack(domain_embeds, dim=0)  # (n_domains, D)
        return self.projectors.projectors["protein"](stacked)
