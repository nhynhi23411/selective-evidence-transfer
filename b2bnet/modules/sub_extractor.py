"""Sub Extractor (DeepSADR Sec 3.4): DSE for drug fragments (GNP encoder,
Eq. 3-4) and GSE for gene/pathway subsequences (Eq. 5-6).

GNP integrates six techniques into a classic message-passing GNN per the
paper: edge feature integration, normalization, dropout, residual
connections, an FFN, and positional encoding. Implemented here with dense
padded-adjacency batching (fragments are small, tens of atoms at most) so no
torch_geometric dependency is required.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rdkit import Chem

    _HAS_RDKIT = True
except ImportError:  # pragma: no cover
    _HAS_RDKIT = False

_ATOM_VOCAB = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H"]  # + "other"
_BOND_VOCAB = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]  # + "other"


def mol_to_graph(smiles: str, max_atoms: int = 48) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (atom_feat [N,F], adj [N,N] weighted by bond-type id+1, mask [N])
    for one fragment. Falls back to a single dummy atom if rdkit is
    unavailable or parsing fails, so the pipeline never hard-crashes on a
    malformed BRICS fragment.
    """
    n_atom_feat = len(_ATOM_VOCAB) + 1 + 2  # one-hot symbol + degree + (aromatic, in_ring)
    if not _HAS_RDKIT:
        return torch.zeros(1, n_atom_feat), torch.zeros(1, 1), torch.ones(1)

    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return torch.zeros(1, n_atom_feat), torch.zeros(1, 1), torch.ones(1)

    n = min(mol.GetNumAtoms(), max_atoms)
    feat = torch.zeros(n, n_atom_feat)
    for i in range(n):
        atom = mol.GetAtomWithIdx(i)
        sym = atom.GetSymbol()
        if sym in _ATOM_VOCAB:
            feat[i, _ATOM_VOCAB.index(sym)] = 1.0
        else:
            feat[i, len(_ATOM_VOCAB)] = 1.0
        feat[i, len(_ATOM_VOCAB) + 1] = atom.GetDegree() / 4.0
        feat[i, len(_ATOM_VOCAB) + 2] = float(atom.GetIsAromatic())

    adj = torch.zeros(n, n)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i >= n or j >= n:
            continue
        bt = str(bond.GetBondType())
        w = (_BOND_VOCAB.index(bt) + 1.0) if bt in _BOND_VOCAB else (len(_BOND_VOCAB) + 1.0)
        adj[i, j] = w
        adj[j, i] = w

    mask = torch.ones(n)
    return feat, adj, mask


def batch_graphs(graphs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Pad a list of (feat, adj, mask) graphs to the same size N_max."""
    n_max = max(g[0].size(0) for g in graphs)
    feat_dim = graphs[0][0].size(1)
    B = len(graphs)
    feat = torch.zeros(B, n_max, feat_dim)
    adj = torch.zeros(B, n_max, n_max)
    mask = torch.zeros(B, n_max)
    for b, (f, a, m) in enumerate(graphs):
        n = f.size(0)
        feat[b, :n] = f
        adj[b, :n, :n] = a
        mask[b, :n] = m
    return feat, adj, mask


class GNPLayer(nn.Module):
    """One message-passing layer: edge-weighted neighbor aggregation ->
    normalization -> dropout -> residual -> FFN (+ another residual)."""

    def __init__(self, dim: int, num_edge_types: int = len(_BOND_VOCAB) + 1, dropout: float = 0.1):
        super().__init__()
        self.edge_embed = nn.Embedding(num_edge_types + 1, dim)  # +1 for "no edge" / padding
        self.msg = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.ReLU(inplace=True), nn.Linear(dim * 2, dim))

    def forward(self, h: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D), adj: (B, N, N) integer edge-type+1 (0 = no edge), mask: (B, N)
        edge_type = adj.long().clamp(max=self.edge_embed.num_embeddings - 1)
        edge_feat = self.edge_embed(edge_type)  # (B, N, N, D)
        has_edge = (adj > 0).float().unsqueeze(-1)  # (B, N, N, 1)

        msg = self.msg(h).unsqueeze(1)  # (B, 1, N, D) -- messages from each neighbor j
        weighted = (msg + edge_feat) * has_edge  # (B, N, N, D)
        agg = weighted.sum(dim=2)  # (B, N, D), sum over neighbors j
        deg = has_edge.sum(dim=2).clamp_min(1.0)  # (B, N, 1)
        agg = agg / deg

        h1 = self.norm1(h + self.dropout(agg))
        h1 = h1 * mask.unsqueeze(-1)
        h2 = self.norm2(h1 + self.dropout(self.ffn(h1)))
        return h2 * mask.unsqueeze(-1)


class GNPEncoder(nn.Module):
    """DSE: BRICS fragment -> fragment-level embedding.

    forward(list of fragment SMILES) -> (num_fragments, dim)
    """

    def __init__(self, dim: int = 128, num_layers: int = 3, max_atoms: int = 48, dropout: float = 0.1):
        super().__init__()
        n_atom_feat = len(_ATOM_VOCAB) + 1 + 2
        self.in_proj = nn.Linear(n_atom_feat, dim)
        self.pos_embed = nn.Embedding(max_atoms, dim)  # positional encoding by atom index
        self.layers = nn.ModuleList([GNPLayer(dim, dropout=dropout) for _ in range(num_layers)])
        self.max_atoms = max_atoms
        self.out_dim = dim

    def forward(self, fragment_smiles: List[str]) -> torch.Tensor:
        graphs = [mol_to_graph(s, self.max_atoms) for s in fragment_smiles]
        feat, adj, mask = batch_graphs(graphs)
        device = self.in_proj.weight.device
        feat, adj, mask = feat.to(device), adj.to(device), mask.to(device)

        h = self.in_proj(feat)
        n = h.size(1)
        pos_ids = torch.arange(n, device=device).clamp(max=self.max_atoms - 1)
        h = h + self.pos_embed(pos_ids).unsqueeze(0)
        h = h * mask.unsqueeze(-1)

        for layer in self.layers:
            h = layer(h, adj, mask)

        denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (h * mask.unsqueeze(-1)).sum(dim=1) / denom
        return pooled  # (num_fragments, dim)


class TrainableFragmentEmbedding(nn.Module):
    """Trainable, hash-based per-fragment embedding table -- the "learn from
    scratch" node-feature source for the from_scratch ablation variant
    (Muc 7.1's DeepSADR-goc baseline: no Tier-1 knowledge, node features are
    a plain trainable table, exactly like the original DeepSADR).

    Deliberately similar to modules.encoders.HashProjectionEncoder but with
    requires_grad=True -- that class is a *frozen* stand-in for a missing
    pretrained encoder (smoke-test only); this one is a real trainable
    embedding, the honest "from scratch" baseline.
    """

    def __init__(self, dim: int, vocab_size: int = 4096, kmer: int = 3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.vocab_size = vocab_size
        self.kmer = kmer

    def _hash(self, fragment_smiles: str) -> int:
        import hashlib

        s = fragment_smiles or ""
        h = hashlib.md5(s.encode("utf-8")).hexdigest()
        return int(h, 16) % self.vocab_size

    def forward(self, fragment_smiles_list: list[str]) -> torch.Tensor:
        device = self.embed.weight.device
        idx = torch.tensor([self._hash(s) for s in fragment_smiles_list], dtype=torch.long, device=device)
        return self.embed(idx)


class GeneSubExtractor(nn.Module):
    """GSE (Eq. 5-6): per-pathway-cluster scalar/vector feature -> embedding.

    Implemented as a shared FC applied to each cluster's raw feature
    (simplification of the paper's m independent f_1..f_m, chosen so the
    module generalizes to a variable number of pathway clusters m).
    """

    def __init__(self, in_dim: int, dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.out_dim = dim

    def forward(self, cluster_features: torch.Tensor) -> torch.Tensor:
        """cluster_features: (num_clusters, in_dim) -> (num_clusters, dim)."""
        return self.net(cluster_features)
