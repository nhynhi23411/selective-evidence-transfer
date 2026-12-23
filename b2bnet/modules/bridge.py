"""BRIDGE(.): map Tier-1 protein/domain embeddings to Tier-2 pathway-cluster
node features, per de cuong Muc 4.3 / 4.5.

Two variants (both implemented, selectable, so the "BRIDGE-mean vs
BRIDGE-attention" ablation row in Muc 7.2 of the proposal is directly runnable):

  - "mean"      : G_sub^k = mean{ z_target,j : j annotated to pathway k }
                  (original formula, kept as an ablation baseline)
  - "attention" : G_sub^k = PMA_bridge({ z_target,j : ... })
                  (proposed default; one learnable seed per pathway, reuses
                  the exact same PMA block as Tier-3 Adaptive Readout)

Pathway membership itself (protein -> GO/KEGG pathway cluster id) is supplied
externally as a mapping built by data/overlap_analysis.py from real GO/KEGG
annotations; this module only does the pooling.
"""
from __future__ import annotations

from typing import Dict, List, Literal

import torch
import torch.nn as nn

from .set_transformer import PoolingMultiheadAttention


class Bridge(nn.Module):
    def __init__(self, dim: int, num_pathways: int, variant: Literal["mean", "attention"] = "attention",
                 num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_pathways = num_pathways
        self.variant = variant
        if variant == "attention":
            # one seed per pathway cluster, as in Muc 4.3: "seed vector hoc duoc rieng cho moi pathway k"
            self.pma = PoolingMultiheadAttention(dim, num_seeds=num_pathways, num_heads=num_heads, dropout=dropout)
        elif variant != "mean":
            raise ValueError(f"unknown bridge variant: {variant}")

    def forward(self, z_target: torch.Tensor, pathway_index: List[List[int]]) -> torch.Tensor:
        """
        z_target: (M, D) all Tier-1 protein/domain embeddings in the batch's
                  BindingDB reference pool (shared across pathways).
        pathway_index: list of length num_pathways; pathway_index[k] is the
                  list of row-indices into z_target annotated to pathway k
                  (via GO/KEGG, computed offline in data/overlap_analysis.py).
        returns: (num_pathways, D) initial node features G_sub^k for Tier-2.
        """
        assert len(pathway_index) == self.num_pathways
        device = z_target.device
        out = torch.zeros(self.num_pathways, self.dim, device=device)

        if self.variant == "mean":
            for k, idx in enumerate(pathway_index):
                if len(idx) == 0:
                    continue  # left as zero-init; flagged by data/overlap_analysis.py if this happens often
                out[k] = z_target[idx].mean(dim=0)
            return out

        # attention variant: PMA needs a batch dim and a padded set per pathway
        max_len = max((len(idx) for idx in pathway_index), default=0)
        if max_len == 0:
            return out
        batch = torch.zeros(self.num_pathways, max_len, self.dim, device=device)
        mask = torch.ones(self.num_pathways, max_len, dtype=torch.bool, device=device)  # True = pad (ignored)
        for k, idx in enumerate(pathway_index):
            if not idx:
                continue
            batch[k, : len(idx)] = z_target[idx]
            mask[k, : len(idx)] = False
        pooled = self.pma(batch, key_padding_mask=mask)  # (num_pathways, num_pathways_seeds, D)
        # each pathway k only needs its own seed's output -> take diagonal-like slice k
        out = pooled[torch.arange(self.num_pathways), torch.arange(self.num_pathways) % pooled.size(1)]
        return out


def build_pathway_index(protein_ids: List[str], protein_to_pathways: Dict[str, List[int]],
                         num_pathways: int) -> List[List[int]]:
    """Invert a protein->pathways annotation map into pathway->protein-row-indices.

    protein_ids: order of rows in z_target (row i corresponds to protein_ids[i]).
    protein_to_pathways: e.g. built from GO/KEGG via gseapy, mapping protein id
        to a list of pathway-cluster ids (the same cluster ids DeepSADR's
        ENRICH() produces, see modules/gene_enrich.py).
    """
    index: List[List[int]] = [[] for _ in range(num_pathways)]
    for row, pid in enumerate(protein_ids):
        for k in protein_to_pathways.get(pid, []):
            if 0 <= k < num_pathways:
                index[k].append(row)
    return index
