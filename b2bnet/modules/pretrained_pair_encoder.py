"""Pair-conditioned latent over frozen pretrained drug/protein embeddings."""
from __future__ import annotations

import torch
import torch.nn as nn


class PretrainedPairEncoder(nn.Module):
    def __init__(self, drug_dim: int = 768, protein_dim: int = 320,
                 hidden_dim: int = 128, latent_dim: int = 64,
                 num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.drug_dim = drug_dim
        self.protein_dim = protein_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.drug_projection = nn.Sequential(
            nn.LayerNorm(drug_dim), nn.Linear(drug_dim, hidden_dim), nn.GELU(),
        )
        self.protein_projection = nn.Sequential(
            nn.LayerNorm(protein_dim), nn.Linear(protein_dim, hidden_dim), nn.GELU(),
        )
        self.drug_base = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim), nn.LayerNorm(latent_dim),
        )
        self.protein_base = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim), nn.LayerNorm(latent_dim),
        )
        self.interaction = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim), nn.LayerNorm(latent_dim),
        )
        # Pair mode starts exactly from the protein-only predictor. Drug-target
        # interaction must improve scaffold validation before it contributes.
        self.interaction_scale = nn.Parameter(torch.tensor(0.0))
        self.classifier = nn.Linear(latent_dim, num_classes)

    def encode_pair(self, drug: torch.Tensor, protein: torch.Tensor,
                    mode: str = "pair") -> torch.Tensor:
        if mode not in {"pair", "drug_only", "protein_only"}:
            raise ValueError(f"unknown pair-encoder mode {mode!r}")
        drug_hidden = self.drug_projection(drug)
        protein_hidden = self.protein_projection(protein)
        if mode == "drug_only":
            return self.drug_base(drug_hidden)
        if mode == "protein_only":
            return self.protein_base(protein_hidden)
        features = torch.cat([
            drug_hidden, protein_hidden, drug_hidden * protein_hidden,
            (drug_hidden - protein_hidden).abs(),
        ], dim=-1)
        return self.protein_base(protein_hidden) + self.interaction_scale * self.interaction(features)

    def forward(self, drug: torch.Tensor, protein: torch.Tensor,
                mode: str = "pair") -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode_pair(drug, protein, mode=mode)
        return self.classifier(latent), latent
