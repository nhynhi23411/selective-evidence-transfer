"""Gradient-informed adaptive modality dropout (GRAM-DTI Sec 3.2, Eq. 4-5).

At each training step, track an EMA of per-modality gradient-contribution
magnitude (computed from L_bi + L_IC50, deliberately excluding L_vol per the
paper's Sec 4 "Pre-training" note, to avoid computational circularity). With
probability p_drop, drop either the dominant modality (mean + 1.5*std) or the
least-contributing one; otherwise keep all modalities.

This module is stateful (keeps a running history per modality) so it is
instantiated once per Tier-1 model and called every training step.
"""
from __future__ import annotations

import random
from typing import List, Optional

import torch


class AdaptiveModalityDropout:
    def __init__(self, modality_names: List[str], history_len: int = 20, decay: float = 0.9,
                 p_drop: float = 0.3, dominance_mult: float = 1.5, seed: Optional[int] = None):
        self.names = list(modality_names)
        self.history_len = history_len
        self.decay = decay
        self.p_drop = p_drop
        self.dominance_mult = dominance_mult
        self._history = {m: [] for m in self.names}
        self._rng = random.Random(seed)

    def _ema(self, name: str) -> float:
        hist = self._history[name]
        if not hist:
            return 0.0
        weights = [self.decay ** k for k in range(len(hist))]
        num = sum(w * g for w, g in zip(weights, reversed(hist)))
        den = sum(weights)
        return num / den

    def update(self, embeddings: dict[str, torch.Tensor], loss: torch.Tensor) -> None:
        """Call after computing L = lambda2*L_bi + lambda3*L_IC50 (with
        requires_grad embeddings, retain_graph=True upstream) to record this
        step's per-modality gradient-contribution magnitude (Eq. 4).
        """
        grads = torch.autograd.grad(
            loss, [embeddings[m] for m in self.names], retain_graph=True, allow_unused=True
        )
        for name, g in zip(self.names, grads):
            gnorm = 0.0 if g is None else g.norm(dim=-1).mean().item()
            hist = self._history[name]
            hist.append(gnorm)
            if len(hist) > self.history_len:
                hist.pop(0)

    def sample_drop(self) -> Optional[str]:
        """Decide which modality (if any) to drop for the *next* forward pass
        of the volume-based contrastive loss (Eq. 5)."""
        if self._rng.random() > self.p_drop:
            return None
        scores = {m: self._ema(m) for m in self.names}
        if not any(scores.values()):
            return None
        mean = sum(scores.values()) / len(scores)
        var = sum((s - mean) ** 2 for s in scores.values()) / len(scores)
        std = var ** 0.5
        dominant = max(scores, key=scores.get)
        if scores[dominant] > mean + self.dominance_mult * std:
            return dominant
        return min(scores, key=scores.get)

    def state_dict(self) -> dict:
        return {"history": self._history}

    def load_state_dict(self, state: dict) -> None:
        self._history = state["history"]
