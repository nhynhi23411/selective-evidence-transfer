"""Subsequence Interaction graph + Supervised Graph Autoencoder (DeepSADR
Sec 3.5, Eq. 7-11): bilinear interaction score -> threshold selection ->
bipartite adjacency -> VGAE-style encoder producing node embeddings Z.

Used identically by Tier 2 (cell line) and Tier 3 (patient, frozen), the
only difference being which node-feature set (Tang 1 z_drug / BRIDGE output,
vs plain DeepSADR features) is fed in -- that choice lives in models/, not
here.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class BilinearInteraction(nn.Module):
    """R = sigmoid(d_hat W g_hat^T), Eq. 7-8."""

    def __init__(self, drug_dim: int, gene_dim: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(drug_dim, gene_dim))
        nn.init.xavier_uniform_(self.W)

    def forward(self, drug_feats: torch.Tensor, gene_feats: torch.Tensor) -> torch.Tensor:
        # drug_feats: (n, ed), gene_feats: (m, eg) -> R: (n, m)
        return torch.sigmoid(drug_feats @ self.W @ gene_feats.t())


def threshold_select(R: torch.Tensor, t: float) -> torch.Tensor:
    """R_hat[i,j] = R[i,j] if R[i,j] >= t else 0, Eq. 10."""
    return torch.where(R >= t, R, torch.zeros_like(R))


def build_bipartite_adjacency(R_hat: torch.Tensor) -> torch.Tensor:
    """A = [[0, R_hat], [R_hat^T, 0]], Eq. 9. Returns (n+m, n+m)."""
    n, m = R_hat.shape
    top = torch.cat([torch.zeros(n, n, device=R_hat.device), R_hat], dim=1)
    bottom = torch.cat([R_hat.t(), torch.zeros(m, m, device=R_hat.device)], dim=1)
    return torch.cat([top, bottom], dim=0)


def normalize_adjacency(A: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Symmetric normalization D^-1/2 (A+I) D^-1/2, standard GCN propagation rule."""
    n = A.size(0)
    A_hat = A + torch.eye(n, device=A.device)
    deg = A_hat.sum(dim=1).clamp_min(eps)
    d_inv_sqrt = deg.pow(-0.5)
    return d_inv_sqrt.unsqueeze(1) * A_hat * d_inv_sqrt.unsqueeze(0)


class DenseGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        return self.dropout(A_norm @ self.lin(x))


class SGAEEncoder(nn.Module):
    """VGAE-style encoder: shared GCN base, then mu/logvar heads (Kipf & Welling, 2016)."""

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int, dropout: float = 0.1):
        super().__init__()
        self.base = DenseGCNLayer(in_dim, hidden_dim, dropout=dropout)
        self.act = nn.ReLU(inplace=True)
        self.mu_layer = DenseGCNLayer(hidden_dim, latent_dim, dropout=0.0)
        self.logvar_layer = DenseGCNLayer(hidden_dim, latent_dim, dropout=0.0)

    def forward(self, x: torch.Tensor, A_norm: torch.Tensor,
                node_mask: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.act(self.base(x, A_norm))
        if node_mask is not None:
            h = h * node_mask.unsqueeze(-1)
        mu = self.mu_layer(h, A_norm)
        logvar = self.logvar_layer(h, A_norm)
        if node_mask is not None:
            mu = mu * node_mask.unsqueeze(-1)
            logvar = logvar * node_mask.unsqueeze(-1)
        # L_T2/L_T3 = MSE - KL (Muc 4.3/4.4, transcribed as published) rewards
        # *larger* KL divergence rather than penalizing it -- confirmed on a
        # real training run to blow exp(logvar) up to inf/NaN within a few
        # epochs if logvar is left unclamped. Clamping is the standard VAE
        # stabilization trick and doesn't change what the objective is
        # rewarding, just stops it from diverging to a non-finite value.
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        return mu, logvar


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    if not torch.is_grad_enabled():
        return mu
    std = torch.exp(0.5 * logvar)
    return mu + std * torch.randn_like(std)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL[q(Z|X,A) || N(0, I)], closed form, averaged over nodes -- the term
    subtracted in L_T2/L_T3 (Eq. 18-19 style loss defined in Muc 4.3/4.4)."""
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


class InnerProductDecoder(nn.Module):
    """Optional standard-VGAE adjacency reconstruction, not part of the
    proposal's stated L_T2/L_T3 (which only uses MSE - KL) but provided so
    an ablation can test whether adding an explicit reconstruction term
    helps -- exposed via configs, off by default.
    """

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(z @ z.t())


class SubsequenceInteractionGraph(nn.Module):
    """End-to-end: node features (drug fragments + gene/pathway clusters) ->
    bilinear R -> threshold -> bipartite graph -> SGAE -> Z.
    """

    def __init__(self, drug_dim: int, gene_dim: int, hidden_dim: int = 128, latent_dim: int = 128,
                 threshold: float = 0.3, dropout: float = 0.1):
        super().__init__()
        assert drug_dim == gene_dim, "drug and gene node features must share a dim to form one node set"
        self.bilinear = BilinearInteraction(drug_dim, gene_dim)
        self.encoder = SGAEEncoder(drug_dim, hidden_dim, latent_dim, dropout=dropout)
        self.threshold = threshold
        self.decoder = InnerProductDecoder()

    def forward(self, drug_feats: torch.Tensor, gene_feats: torch.Tensor):
        R = self.bilinear(drug_feats, gene_feats)
        R_hat = threshold_select(R, self.threshold)
        A = build_bipartite_adjacency(R_hat)
        A_norm = normalize_adjacency(A)
        X = torch.cat([drug_feats, gene_feats], dim=0)
        mu, logvar = self.encoder(X, A_norm)
        z = reparameterize(mu, logvar)
        n = drug_feats.size(0)
        z_drug, z_gene = z[:n], z[n:]
        return {
            "R": R,
            "A": A,
            "z": z,
            "z_drug": z_drug,
            "z_gene": z_gene,
            "mu": mu,
            "logvar": logvar,
        }

    def forward_padded(self, drug_feats_list: list[torch.Tensor], gene_feats_list: list[torch.Tensor]):
        """Vectorized batch path with padding for variable-size graphs."""
        batch = len(drug_feats_list)
        max_d = max(x.size(0) for x in drug_feats_list)
        max_g = max(x.size(0) for x in gene_feats_list)
        dim = drug_feats_list[0].size(1)
        device = drug_feats_list[0].device
        d_pad = torch.zeros(batch, max_d, dim, device=device)
        g_pad = torch.zeros(batch, max_g, dim, device=device)
        d_mask = torch.zeros(batch, max_d, dtype=torch.bool, device=device)
        g_mask = torch.zeros(batch, max_g, dtype=torch.bool, device=device)
        for b, (d, g) in enumerate(zip(drug_feats_list, gene_feats_list)):
            d_pad[b, :d.size(0)] = d
            g_pad[b, :g.size(0)] = g
            d_mask[b, :d.size(0)] = True
            g_mask[b, :g.size(0)] = True

        R = torch.sigmoid(torch.einsum("bnd,df,bmf->bnm", d_pad, self.bilinear.W, g_pad))
        pair_mask = d_mask.unsqueeze(-1) & g_mask.unsqueeze(1)
        R_hat = torch.where((R >= self.threshold) & pair_mask, R, torch.zeros_like(R))
        total = max_d + max_g
        A = torch.zeros(batch, total, total, device=device)
        A[:, :max_d, max_d:] = R_hat
        A[:, max_d:, :max_d] = R_hat.transpose(1, 2)
        valid = torch.cat([d_mask, g_mask], dim=1)
        eye = torch.eye(total, device=device).unsqueeze(0) * valid.unsqueeze(-1)
        A_hat = A + eye
        deg = A_hat.sum(dim=-1).clamp_min(1e-6)
        A_norm = deg.rsqrt().unsqueeze(-1) * A_hat * deg.rsqrt().unsqueeze(-2)
        X = torch.cat([d_pad, g_pad], dim=1) * valid.unsqueeze(-1)
        mu, logvar = self.encoder(X, A_norm, node_mask=valid)
        z = reparameterize(mu, logvar) * valid.unsqueeze(-1)
        return {"R": R, "A": A, "z": z, "mu": mu, "logvar": logvar, "node_mask": valid}
