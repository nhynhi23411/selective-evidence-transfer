"""Frozen modality encoders (Tang 1).

The proposal calls for MolFormer-XL (SMILES), MolT5 (text/HTA), ESM-2
(protein), all frozen, per GRAM-DTI. Downloading and running those real
checkpoints needs internet + several GB of weights + (for ESM-2/MolFormer)
a GPU to be practical -- none of which this dev environment guarantees.

So this module gives two interchangeable encoder implementations behind the
same interface:

  - HFFrozenEncoder: wraps any real HuggingFace checkpoint (pass the model
    name via config, e.g. "ibm/MoLFormer-XL-both-10pct", "laituan245/molt5-base",
    "facebook/esm2_t12_35M_UR50D"). Use this for actual pretraining runs.

  - HashProjectionEncoder: a deterministic, dependency-free stand-in that
    turns a string into a fixed-size vector via hashed n-gram bag-of-tokens
    projected through a (frozen, randomly-initialized) linear layer. It
    produces *not-semantically-meaningful* embeddings -- only use it to unit
    test tensor shapes / training loop plumbing end-to-end without a GPU or
    a network connection. It is what tests/test_end_to_end_synthetic.py uses.

Both return (pooled_embedding, token_embeddings, token_mask) so downstream
code can do either global pooling or the fragment/domain-level pooling
described in Muc 4.2 of the proposal.
"""
from __future__ import annotations

import hashlib
from typing import List, Tuple

import torch
import torch.nn as nn


class BaseFrozenEncoder(nn.Module):
    out_dim: int

    def forward(self, sequences: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class HFFrozenEncoder(BaseFrozenEncoder):
    """Real pretrained encoder via transformers.AutoModel, frozen (eval + no_grad).

    Requires: `pip install transformers` (already a dependency) and, for the
    real checkpoints, internet access + disk space on first use.
    """

    def __init__(self, model_name: str, max_length: int = 256, device: str = "cpu"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.max_length = max_length
        self.out_dim = self.model.config.hidden_size

    @property
    def device(self) -> torch.device:
        # Derived dynamically (not a stored string) so a later `.to(device)`
        # call on this module -- e.g. from the training script moving the
        # whole Tier1Model to cuda -- is actually respected here instead of
        # silently leaving tokenized inputs on the device set at construction.
        return next(self.model.parameters()).device

    @torch.no_grad()
    def forward(self, sequences: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            sequences, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length
        ).to(self.device)
        out = self.model(**enc)
        tokens = out.last_hidden_state  # (B, L, D)
        mask = enc["attention_mask"].bool()  # (B, L), True = real token
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (tokens * mask.unsqueeze(-1)).sum(dim=1) / denom
        return pooled, tokens, mask


class HashProjectionEncoder(BaseFrozenEncoder):
    """Dependency-free deterministic fallback encoder for smoke tests.

    NOT a substitute for MolFormer-XL/MolT5/ESM-2 in a real run -- it carries
    no chemical or biological knowledge. Its only job is to produce
    fixed-size, differentiable-downstream, shape-correct embeddings so the
    rest of the B2B-Net pipeline can be exercised without a GPU or network.
    """

    def __init__(self, out_dim: int = 128, vocab_size: int = 8192, max_length: int = 64, kmer: int = 3):
        super().__init__()
        self.out_dim = out_dim
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.kmer = kmer
        self.embed = nn.Embedding(vocab_size, out_dim)
        nn.init.normal_(self.embed.weight, std=0.02)
        for p in self.parameters():
            p.requires_grad = False

    def _tokenize(self, s: str) -> List[int]:
        s = s or ""
        ids = []
        for i in range(0, max(1, len(s) - self.kmer + 1), 1):
            kmer = s[i : i + self.kmer] or s
            h = int(hashlib.md5(kmer.encode("utf-8")).hexdigest(), 16) % self.vocab_size
            ids.append(h)
            if len(ids) >= self.max_length:
                break
        if not ids:
            ids = [0]
        return ids

    def forward(self, sequences: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.embed.weight.device
        batch_ids = [self._tokenize(s) for s in sequences]
        L = max(len(ids) for ids in batch_ids)
        idx = torch.zeros(len(sequences), L, dtype=torch.long, device=device)
        mask = torch.zeros(len(sequences), L, dtype=torch.bool, device=device)
        for i, ids in enumerate(batch_ids):
            idx[i, : len(ids)] = torch.tensor(ids, device=device)
            mask[i, : len(ids)] = True
        tokens = self.embed(idx)  # (B, L, D)
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (tokens * mask.unsqueeze(-1)).sum(dim=1) / denom
        return pooled, tokens, mask


def build_encoder(kind: str, **kwargs) -> BaseFrozenEncoder:
    if kind == "hf":
        return HFFrozenEncoder(**kwargs)
    if kind == "hash":
        return HashProjectionEncoder(**kwargs)
    raise ValueError(f"unknown encoder kind: {kind}")
