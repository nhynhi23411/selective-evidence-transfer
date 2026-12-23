"""Fold-hierarchical analysis for Stage-2 fixed-checkpoint corruption."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("checkpoints/pretrained_pair_fixed_corruption/full_4fold_3seed")


def bootstrap(values, n=50000, seed=20260822):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n, len(values)), replace=True).mean(1)
    return np.quantile(means, [0.025, 0.975])


def main() -> None:
    run_rows, drug_rows = [], []
    for fold in range(4):
        payload = json.loads((ROOT / f"fold_{fold}.results.json").read_text(encoding="utf-8"))
        for run in payload["runs"]:
            for condition, metric in run["result"]["conditions"].items():
                run_rows.append({
                    "fold": fold, "seed": run["seed"], "condition": condition,
                    "macro_auc": metric["macro_auc"],
                    "supported_macro_auc": metric["supported_macro_auc"],
                })
                for drug, value in metric["per_drug"].items():
                    if value["evidence_supported"]:
                        drug_rows.append({
                            "fold": fold, "seed": run["seed"], "condition": condition,
                            "drug": drug, "auc": value["auc"], "mean_alpha": value["mean_alpha"],
                        })
    runs, drugs = pd.DataFrame(run_rows), pd.DataFrame(drug_rows)
    fold_means = (runs.groupby(["fold", "condition"], as_index=False)
                  .agg(supported_macro_auc=("supported_macro_auc", "mean"),
                       macro_auc=("macro_auc", "mean")))
    observed = (fold_means[fold_means.condition == "observed"]
                .set_index("fold")["supported_macro_auc"])
    rows = []
    for condition, group in fold_means.groupby("condition"):
        group = group.sort_values("fold")
        delta = group.supported_macro_auc.to_numpy() - observed.loc[group.fold].to_numpy()
        ci = bootstrap(delta)
        rows.append({
            "condition": condition,
            "supported_macro_auc": group.supported_macro_auc.mean(),
            "delta_vs_observed": delta.mean(), "ci_low": ci[0], "ci_high": ci[1],
            "worst_fold_delta": delta.min(), "fold_wins": int((delta > 0).sum()),
        })
    summary = pd.DataFrame(rows).sort_values("condition")
    drug_means = (drugs.groupby(["fold", "condition", "drug"], as_index=False)
                  .agg(auc=("auc", "mean"), mean_alpha=("mean_alpha", "mean")))
    obs_drug = (drug_means[drug_means.condition == "observed"]
                [["fold", "drug", "auc"]].rename(columns={"auc": "observed_auc"}))
    drug_means = drug_means.merge(obs_drug, on=["fold", "drug"])
    drug_means["delta_vs_observed"] = drug_means.auc - drug_means.observed_auc
    runs.to_csv(ROOT / "run_metrics.csv", index=False)
    fold_means.to_csv(ROOT / "fold_condition_means.csv", index=False)
    summary.to_csv(ROOT / "condition_summary.csv", index=False)
    drug_means.to_csv(ROOT / "supported_drug_conditions.csv", index=False)

    priority = ["observed", "zero", "removal_025", "removal_050", "removal_075", "removal_100",
                "pathway_shuffle_025", "pathway_shuffle_050", "pathway_shuffle_075", "pathway_shuffle_100",
                "noise_025", "noise_050", "noise_075", "noise_100", "drug_shuffle"]
    lines = [
        "# Fixed-checkpoint corruption under repeated held-out-drug CV", "",
        "Four independent drug folds, three matched training seeds per fold. Models are trained once on observed evidence; only test-time evidence changes.", "",
        "| Condition | Supported macro-AUC | Delta vs observed (95% fold-bootstrap CI) | Worst fold delta |",
        "|---|---:|---:|---:|",
    ]
    for condition in priority:
        row = summary[summary.condition == condition].iloc[0]
        lines.append(
            f"| {condition} | {row.supported_macro_auc:.4f} | {row.delta_vs_observed:+.4f} "
            f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}] | {row.worst_fold_delta:+.4f} |"
        )
    sorafenib = drug_means[(drug_means.drug.str.casefold() == "sorafenib") &
                            (drug_means.condition.isin(priority))].set_index("condition")
    lines += ["", "## Sorafenib missingness failure", "",
              "| Condition | AUC | Mean alpha | Delta vs observed |", "|---|---:|---:|---:|"]
    for condition in ["observed", "zero", "removal_025", "removal_050", "removal_075", "removal_100"]:
        row = sorafenib.loc[condition]
        lines.append(f"| {condition} | {row.auc:.4f} | {row.mean_alpha:.4f} | {row.delta_vs_observed:+.4f} |")
    lines += ["", "Interpretation: density-only abstention is stable to corruptions that preserve the high OOD coverage count, but partial removal can move dense evidence into the nominal training range and reactivate harmful transfer. The final reliability estimator must model missingness/support geometry rather than count alone."]
    report = "\n".join(lines) + "\n"
    (ROOT / "REPORT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
