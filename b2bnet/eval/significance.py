"""Statistical significance plan added to de cuong Muc 7.3: bootstrap 95% CI
(Efron & Tibshirani, 1994) + paired Wilcoxon signed-rank test across seeds,
comparing B2B-Net against DeepSADR-goc per drug. Run with >= 10 seeds, per
the doc's requirement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import wilcoxon


@dataclass
class SignificanceResult:
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    wilcoxon_stat: float
    p_value: float
    n_seeds: int
    significant_at_05: bool


def bootstrap_ci(values: Sequence[float], n_boot: int = 10000, ci: float = 0.95, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    alpha = (1 - ci) / 2
    return float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))


def compare_methods(scores_a: Sequence[float], scores_b: Sequence[float], min_seeds: int = 10) -> SignificanceResult:
    """scores_a, scores_b: per-seed metric (e.g. AUC) for method A (B2B-Net)
    and method B (DeepSADR-goc) on the *same* seeds/splits (paired).
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    assert len(a) == len(b), "paired comparison requires equal-length, seed-aligned score lists"
    if len(a) < min_seeds:
        raise ValueError(
            f"only {len(a)} seeds provided; de cuong Muc 7.3 requires >= {min_seeds} for a valid comparison"
        )

    diff = a - b
    ci_low, ci_high = bootstrap_ci(diff)
    try:
        stat, p = wilcoxon(a, b)
    except ValueError:
        # wilcoxon raises if all diffs are zero
        stat, p = 0.0, 1.0

    return SignificanceResult(
        mean_a=float(a.mean()), mean_b=float(b.mean()), diff=float(diff.mean()),
        ci_low=ci_low, ci_high=ci_high, wilcoxon_stat=float(stat), p_value=float(p),
        n_seeds=len(a), significant_at_05=p < 0.05,
    )


def format_result(name_a: str, name_b: str, result: SignificanceResult) -> str:
    verdict = "co y nghia thong ke (p < 0.05)" if result.significant_at_05 else \
        "KHONG dat y nghia thong ke -- bao cao trung thuc theo Muc 7.3/8, khong coi la that bai"
    return (
        f"{name_a} vs {name_b} (n={result.n_seeds} seeds): "
        f"mean {result.mean_a:.4f} vs {result.mean_b:.4f}, diff={result.diff:+.4f} "
        f"[95% CI {result.ci_low:+.4f}, {result.ci_high:+.4f}], "
        f"Wilcoxon p={result.p_value:.4f} -> {verdict}"
    )
