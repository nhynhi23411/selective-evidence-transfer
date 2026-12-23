"""Hierarchical analysis of repeated held-out-drug CV experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


METHODS = (
    "zero", "adaptive_zero", "static", "concat", "attention", "unnormalized",
    "ood_abstention",
)
ROOT = Path("checkpoints/pretrained_pair_cv_repeats")


def bootstrap_folds(values, n=50000, seed=20260822):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(values, size=(n, len(values)), replace=True).mean(1)
    return np.quantile(sampled, [0.025, 0.975])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument(
        "--title",
        default="Repeated held-out-drug fusion benchmark (4 folds x 3 training seeds)",
    )
    parser.add_argument(
        "--protocol-note",
        default=("All 22 Tier-2 drugs occur in exactly one test fold; each fold "
                 "contains two of the eight evidence-supported drugs."),
    )
    args = parser.parse_args()
    root = args.root
    methods = tuple(args.methods)
    title = args.title
    protocol_note = args.protocol_note
    if "scaffold" in root.as_posix().casefold() and args.title.startswith("Repeated held-out-drug"):
        title = "Scaffold-disjoint fusion benchmark (4 folds x 3 training seeds)"
        protocol_note = (
            "All 22 Tier-2 drugs occur in exactly one Bemis-Murcko "
            "scaffold-disjoint test fold; each fold contains two of the eight "
            "evidence-supported drugs."
        )
    if not methods or methods[0] != "zero":
        raise ValueError("the first analysis method must be the zero-evidence baseline")
    run_rows, drug_rows = [], []
    for method in methods:
        for fold in range(4):
            payload = json.loads((root / method / f"fold_{fold}.results.json").read_text(encoding="utf-8"))
            for run in payload["runs"]:
                metric = run["metrics"]
                run_rows.append({
                    "method": method, "fold": fold, "seed": run["train_seed"],
                    "macro_auc": metric["macro_auc"],
                    "supported_macro_auc": metric["supported_macro_auc"],
                    "unsupported_macro_auc": metric["unsupported_macro_auc"],
                    "bce": metric["bce"],
                    "density_threshold": metric.get("density_abstention_threshold"),
                })
                for drug, value in metric["per_drug"].items():
                    if value["evidence_supported"]:
                        drug_rows.append({
                            "method": method, "fold": fold, "seed": run["train_seed"],
                            "drug": drug, "auc": value["auc"],
                            "mean_gate": value.get("mean_gate", np.nan),
                        })
    runs, drugs = pd.DataFrame(run_rows), pd.DataFrame(drug_rows)
    root.mkdir(parents=True, exist_ok=True)
    runs.to_csv(root / "run_metrics.csv", index=False)
    fold_means = (runs.groupby(["method", "fold"], as_index=False)
                  .agg(macro_auc=("macro_auc", "mean"),
                       supported_macro_auc=("supported_macro_auc", "mean"),
                       unsupported_macro_auc=("unsupported_macro_auc", "mean"),
                       bce=("bce", "mean")))
    fold_means.to_csv(root / "fold_means.csv", index=False)
    drug_means = (drugs.groupby(["method", "fold", "drug"], as_index=False)
                  .agg(auc=("auc", "mean"), auc_sd=("auc", "std"),
                       mean_gate=("mean_gate", "mean")))
    pivot = drug_means.pivot(index=["fold", "drug"], columns="method", values="auc").reset_index()
    for method in methods[1:]:
        pivot[f"{method}_minus_zero"] = pivot[method] - pivot["zero"]
    pivot.to_csv(root / "supported_drug_utility.csv", index=False)

    comparison_rows = []
    for method in methods[1:]:
        method_folds = fold_means[fold_means.method == method].sort_values("fold")
        zero_folds = fold_means[fold_means.method == "zero"].sort_values("fold")
        for metric in ("macro_auc", "supported_macro_auc", "unsupported_macro_auc", "bce"):
            delta = method_folds[metric].to_numpy() - zero_folds[metric].to_numpy()
            ci = bootstrap_folds(delta)
            comparison_rows.append({
                "method": method, "metric": metric, "mean_delta": delta.mean(),
                "ci_low": ci[0], "ci_high": ci[1],
                "fold_wins": int((delta > 0).sum()),
                "wilcoxon_p": float(wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0,
            })
    comparisons = pd.DataFrame(comparison_rows)
    comparisons.to_csv(root / "paired_fold_comparisons.csv", index=False)

    paired_runs = runs[runs.method != "zero"].merge(
        runs[runs.method == "zero"], on=["fold", "seed"],
        suffixes=("", "_zero"), validate="many_to_one",
    )
    for metric in ("macro_auc", "supported_macro_auc", "unsupported_macro_auc", "bce"):
        paired_runs[f"{metric}_delta"] = paired_runs[metric] - paired_runs[f"{metric}_zero"]
    paired_runs.to_csv(root / "paired_run_deltas.csv", index=False)

    summary_rows = []
    for method in methods:
        subset = fold_means[fold_means.method == method]
        utility = (pivot[f"{method}_minus_zero"].to_numpy()
                   if method != "zero" else np.zeros(len(pivot)))
        summary_rows.append({
            "method": method,
            "macro_auc": subset.macro_auc.mean(),
            "supported_macro_auc": subset.supported_macro_auc.mean(),
            "unsupported_macro_auc": subset.unsupported_macro_auc.mean(),
            "bce": subset.bce.mean(),
            "worst_drug_regret": utility.min(),
            "best_drug_gain": utility.max(),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(root / "summary.csv", index=False)

    if "ood_abstention" in methods:
        ood_gate = (drug_means[drug_means.method == "ood_abstention"]
                    .merge(pivot[["fold", "drug", "ood_abstention_minus_zero"]], on=["fold", "drug"]))
        rho, rho_p = spearmanr(ood_gate.mean_gate, ood_gate.ood_abstention_minus_zero)
    else:
        rho, rho_p = np.nan, np.nan
    lines = [
        f"# {title}", "",
        f"{protocol_note} Fold metrics are first averaged over three matched training seeds, then compared across four folds.", "",
        "| Method | Macro-AUC | Supported macro-AUC | Unsupported macro-AUC | Worst supported-drug regret |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {row['macro_auc']:.4f} | {row['supported_macro_auc']:.4f} | "
            f"{row['unsupported_macro_auc']:.4f} | {row['worst_drug_regret']:+.4f} |"
        )
    lines += ["", "| Method vs zero | Supported delta (95% fold-bootstrap CI) | Fold wins | Wilcoxon p |",
              "|---|---:|---:|---:|"]
    for method in methods[1:]:
        row = comparisons[(comparisons.method == method) &
                          (comparisons.metric == "supported_macro_auc")].iloc[0]
        lines.append(
            f"| {method} | {row.mean_delta:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}] | "
            f"{int(row.fold_wins)}/4 | {row.wilcoxon_p:.4f} |"
        )
    if "ood_abstention" in methods:
        macro_row = comparisons[(comparisons.method == "ood_abstention") &
                                (comparisons.metric == "macro_auc")].iloc[0]
        unsupported_row = comparisons[(comparisons.method == "ood_abstention") &
                                      (comparisons.metric == "unsupported_macro_auc")].iloc[0]
        ood_runs = paired_runs[paired_runs.method == "ood_abstention"]
        lines += [
            "",
            (f"Across all test drugs, OOD abstention changes macro-AUC by "
             f"{macro_row.mean_delta:+.4f} [{macro_row.ci_low:+.4f}, "
             f"{macro_row.ci_high:+.4f}]. On unsupported drugs the delta is "
             f"{unsupported_row.mean_delta:+.4f} [{unsupported_row.ci_low:+.4f}, "
             f"{unsupported_row.ci_high:+.4f}]. The worst matched run-level "
             f"overall delta is {ood_runs.macro_auc_delta.min():+.4f}; run-level "
             "values are diagnostic only because folds, not seeds, are the "
             "independent comparison units."),
            "",
            "| Supported drug | OOD minus zero AUC |",
            "|---|---:|",
        ]
        for row in pivot.sort_values(["fold", "drug"]).itertuples():
            lines.append(f"| {row.drug} | {row.ood_abstention_minus_zero:+.4f} |")
    lines += ["", f"OOD-abstention gate-versus-utility across eight supported drugs: Spearman rho={rho:.3f}, p={rho_p:.3f}.", "",
              "Interpretation: zero is the matched no-evidence baseline; OOD abstention suppresses evidence density outside training support. The positive supported-drug delta together with a negative unsupported-drug delta indicates a training-level spillover: unsupported test drugs receive no evidence at inference, but their shared predictor was trained jointly with evidence-supported drugs. Thus the current result supports selective evidence utility and residual negative transfer, not an overall performance claim or complete safety. Four folds are sufficient for a directional mechanism result, not a definitive population-level significance claim. The per-drug table and worst-case regret are therefore primary alongside the mean."]
    report = "\n".join(lines) + "\n"
    (root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
