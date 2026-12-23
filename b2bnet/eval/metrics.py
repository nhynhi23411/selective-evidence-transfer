"""Standard metrics matching both original papers, de cuong Muc 7.3."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auc_aupr(y_true: Sequence[float], y_score: Sequence[float]) -> dict:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return {"auc": float("nan"), "aupr": float("nan")}
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "aupr": float(average_precision_score(y_true, y_score)),
    }


def recall_at_k(similarity: np.ndarray, ground_truth_idx: Sequence[int], k: int) -> float:
    """similarity: (num_queries, num_candidates), higher = more relevant.
    ground_truth_idx[i] = the correct candidate index for query i.
    Used for Tier-1 zero-shot retrieval (Recall@K), Muc 7.3.
    """
    topk = np.argsort(-similarity, axis=1)[:, :k]
    hits = [gt in row for gt, row in zip(ground_truth_idx, topk)]
    return float(np.mean(hits))
