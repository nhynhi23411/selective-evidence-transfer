"""Quantitative interpretability validation added to de cuong Muc 4.6 / 7.3:
compare learned Tier-1 attention weights (drug fragment <-> protein domain)
against real binding-site annotations (e.g. from PDBbind), instead of
relying only on the qualitative case study.

This module scores a *given* attention/weight matrix against ground-truth
binding-site membership; extracting the attention matrix itself from a
trained model and extracting binding-site residue ranges from PDBbind/Pfam
are integration glue left to the user's real-data pipeline (see README).
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def domain_binding_site_overlap(attention_weights: np.ndarray, true_binding_domain_idx: int, k: int = 1) -> bool:
    """attention_weights: (num_domains,) attention/relevance score for one
    drug-protein pair's domains (e.g. row of the Tier-1 bilinear/attention
    map, or the domain-level slice of the drug<->domain interaction).
    true_binding_domain_idx: index of the domain that PDBbind's structure
    says actually contains the binding pocket for this pair.
    Returns True if the true domain is within the top-k attended domains.
    """
    topk = np.argsort(-attention_weights)[:k]
    return true_binding_domain_idx in topk


def recall_at_k_binding_site(pairs: Sequence[tuple[np.ndarray, int]], k: int = 1) -> float:
    """pairs: list of (attention_weights, true_binding_domain_idx) across all
    drug-protein pairs with known 3D structure. Returns Recall@K, the metric
    proposed in Muc 4.6 for reporting alongside the qualitative case study.
    """
    hits = [domain_binding_site_overlap(w, idx, k=k) for w, idx in pairs]
    return float(np.mean(hits)) if hits else float("nan")


def random_baseline_recall_at_k(num_domains_per_pair: Sequence[int], k: int = 1, n_trials: int = 1000,
                                 seed: int = 0) -> float:
    """Expected Recall@K under a uniform-random attention baseline, to
    contextualize whether the model's Recall@K (above) beats chance --
    the proposal's "attention ngau nhien/deu" control.
    """
    rng = np.random.default_rng(seed)
    hits: List[bool] = []
    for n_domains in num_domains_per_pair:
        for _ in range(n_trials):
            true_idx = rng.integers(0, n_domains)
            weights = rng.random(n_domains)
            hits.append(domain_binding_site_overlap(weights, true_idx, k=min(k, n_domains)))
    return float(np.mean(hits)) if hits else float("nan")
