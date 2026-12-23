"""Set Transformer building blocks (Lee et al., 2019).

Shared by two places in B2B-Net, per the "tri-axis adaptivity" design in the
proposal (Muc 4.5):
  - Tang 3 Adaptive Readout (DeepSADR): Encoder(SAB stack) + Decoder(PMA+SAB)
  - BRIDGE(.) between Tang 1 and Tang 2 (PMA_bridge): a single PMA block with
    a per-pathway learnable seed vector, replacing fixed mean-pooling.

Only one implementation of MAB/SAB/PMA exists in the codebase; every adaptive
pooling site in B2B-Net instantiates from here, which is the point of the
"one principle, three axes" argument in the proposal document.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttentionBlock(nn.Module):
    """MAB(X, Y) = LayerNorm(H + FF(H)), H = LayerNorm(X + MultiHead(X, Y, Y)).

    This mirrors the SAB(E, Y) formulation in the DeepSADR paper (Eq. 16-17):
    B = E + MultiHead(E, Y, Y); SAB(E, Y) = B + FF(B). We additionally apply
    LayerNorm (standard Set Transformer practice) since the paper's formula is
    a slight simplification of the original Set Transformer block.
    """

    def __init__(self, dim: int, num_heads: int = 4, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln0 = nn.LayerNorm(dim)
        self.ln1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, y: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, Nx, D)  y: (B, Ny, D)
        attn_out, _ = self.attn(x, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        h = self.ln0(x + self.dropout(attn_out))
        out = self.ln1(h + self.dropout(self.ff(h)))
        return out


class SetAttentionBlock(nn.Module):
    """SAB(X) = MAB(X, X) -- self-attention over a set, no positional encoding."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.mab = MultiHeadAttentionBlock(dim, num_heads, dropout=dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.mab(x, x, key_padding_mask=key_padding_mask)


class PoolingMultiheadAttention(nn.Module):
    """PMA_k(X) = MAB(S, FF(X)) with k learnable seed vectors S.

    k=1 reduces a set to a single pooled vector (used by Adaptive Readout's
    Decoder and by PMA_bridge). k>1 can be used for multi-slot pooling.
    """

    def __init__(self, dim: int, num_seeds: int = 1, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.seeds)
        self.pre_ff = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))
        self.mab = MultiHeadAttentionBlock(dim, num_heads, dropout=dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, N, D) -> out: (B, num_seeds, D)
        b = x.size(0)
        s = self.seeds.expand(b, -1, -1)
        h = self.pre_ff(x)
        return self.mab(s, h, key_padding_mask=key_padding_mask)


class AdaptiveReadout(nn.Module):
    """Tang 3 Adaptive Readout (DeepSADR Eq. 12-17).

    Z_bar = AR(Z) = (1/K) * sum_k [Decoder(Encoder(Z))]_k
    Encoder(Z) = SAB^l(Z)                       (l stacked self-attention blocks)
    Decoder(H) = FF( SAB^h( PMA(H), PMA(H) ) )  (PMA pools to 1 seed, then h SABs)

    Returns a single pooled graph-level embedding per sample.
    """

    def __init__(self, dim: int, num_encoder_layers: int = 2, num_decoder_sabs: int = 1,
                 num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.ModuleList([SetAttentionBlock(dim, num_heads, dropout) for _ in range(num_encoder_layers)])
        self.pma = PoolingMultiheadAttention(dim, num_seeds=1, num_heads=num_heads, dropout=dropout)
        self.decoder_sabs = nn.ModuleList([SetAttentionBlock(dim, num_heads, dropout) for _ in range(num_decoder_sabs)])
        self.out_ff = nn.Linear(dim, dim)

    def forward(self, z: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = z
        for sab in self.encoder:
            h = sab(h, key_padding_mask=key_padding_mask)
        pooled = self.pma(h, key_padding_mask=key_padding_mask)  # (B, 1, D)
        for sab in self.decoder_sabs:
            pooled = sab(pooled)
        out = self.out_ff(pooled)
        return out.squeeze(1)  # (B, D)
