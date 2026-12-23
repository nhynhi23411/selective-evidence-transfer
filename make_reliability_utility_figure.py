"""Reliability-score (alpha) vs. empirical evidence utility figure.

Reuses the exact aggregation logic already verified in analyze_cv_repeats.py
(per-drug mean_gate merged with ood_abstention_minus_zero utility, computed
from the real Tier-2 held-out-drug and scaffold-disjoint CV runs) -- this
replaces an earlier figure/statistic (rho=0.039) that was mistakenly sourced
from a stale, pre-pretrained-encoder Tier-3 patient-level directory
(checkpoints/fixed_checkpoint_audit/, dated 2026-08-22) unrelated to the
Tier-2 mechanism results the paper actually reports.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METHOD = "ood_abstention"
PROTOCOLS = [
    ("Held-out-drug CV", Path("checkpoints/pretrained_pair_cv_repeats")),
    ("Scaffold-disjoint CV", Path("checkpoints/pretrained_pair_scaffold_cv/results")),
]
COLORS = ["#0072B2", "#E69F00"]
OUT = Path("paper_artifacts/figures/reliability_alpha_utility.png")


def load_drug_means(root: Path) -> pd.DataFrame:
    rows = []
    for method in ("zero", METHOD):
        for fold in range(4):
            payload = json.loads((root / method / f"fold_{fold}.results.json").read_text(encoding="utf-8"))
            for run in payload["runs"]:
                metric = run["metrics"]
                for drug, value in metric["per_drug"].items():
                    if value["evidence_supported"]:
                        rows.append({
                            "method": method, "fold": fold, "drug": drug,
                            "seed": run.get("seed", run.get("train_seed")),
                            "auc": value["auc"], "mean_gate": value.get("mean_gate", np.nan),
                        })
    df = pd.DataFrame(rows)
    # Pair each seed's evidence run with the same seed's no-evidence run, so
    # the per-seed spread of the utility survives into the figure as error
    # bars instead of being averaged away.
    paired = df[df.method == METHOD].merge(
        df[df.method == "zero"][["fold", "seed", "drug", "auc"]],
        on=["fold", "seed", "drug"], suffixes=("", "_zero"), how="inner",
    )
    paired["utility"] = paired["auc"] - paired["auc_zero"]
    out = paired.groupby(["fold", "drug"], as_index=False).agg(
        mean_gate=("mean_gate", "mean"),
        gate_sd=("mean_gate", "std"),
        utility=("utility", "mean"),
        utility_sd=("utility", "std"),
        n_seeds=("utility", "size"),
    )
    return out.fillna({"gate_sd": 0.0, "utility_sd": 0.0})


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, (label, root), color in zip(axes, PROTOCOLS, COLORS):
        data = load_drug_means(root)
        rho, p = spearmanr(data["mean_gate"], data["utility"])
        ax.axhline(0, color="#666666", linewidth=0.9, zorder=1)
        ax.errorbar(data["mean_gate"], data["utility"],
                    xerr=data["gate_sd"], yerr=data["utility_sd"],
                    fmt="none", ecolor=color, elinewidth=0.9, capsize=2.5,
                    alpha=0.55, zorder=2)
        ax.scatter(data["mean_gate"], data["utility"], s=64, color=color,
                   edgecolor="white", linewidth=0.8, zorder=3)
        for _, row in data.iterrows():
            ax.annotate(row["drug"], (row["mean_gate"], row["utility"]),
                        fontsize=7, xytext=(4, 3), textcoords="offset points", color="#333333")
        ax.set_xlabel(r"Mean gate value $\alpha$ (evidence-supported drugs)")
        ax.set_title(f"{label}\nSpearman $\\rho$={rho:.3f}, $p$={p:.3f}, $n$={len(data)}", fontsize=10)
        ax.set_xlim(-0.02, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Evidence utility\n(AUC$_{\\text{OOD abstention}}$ $-$ AUC$_{\\text{zero}}$)")
    fig.suptitle(
        "Reliability score does not reliably track evidence utility",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    print(f"saved {OUT}")

    for label, root in PROTOCOLS:
        data = load_drug_means(root)
        rho, p = spearmanr(data["mean_gate"], data["utility"])
        print(f"{label}: n={len(data)} rho={rho:.4f} p={p:.4f}")


if __name__ == "__main__":
    main()
