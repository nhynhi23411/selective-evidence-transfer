"""Paired analysis of Tier-2 drug-conditioned held-out evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


CONDITIONS = ("observed", "zero", "drug_shuffle", "pathway_shuffle")


def bootstrap_ci(values, n=20000, seed=20260822):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="checkpoints/drug_conditioned_tier2_eval")
    args = parser.parse_args()
    root = Path(args.root)
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    results = {
        condition: json.loads((root / condition / "results.json").read_text(encoding="utf-8"))
        for condition in CONDITIONS
    }

    seed_rows, drug_rows = [], []
    for condition, result in results.items():
        for seed, metric in zip(result["seeds"], result["seed_metrics"]):
            seed_rows.append({
                "condition": condition, "seed": seed,
                "macro_auc": metric["macro_auc"], "pooled_auc": metric["auc"],
                "supported_macro_auc": metric["supported_macro_auc"],
                "unsupported_macro_auc": metric["unsupported_macro_auc"],
                "bce": metric["bce"], "aupr": metric["aupr"],
            })
            for drug, values in metric["per_drug"].items():
                drug_rows.append({
                    "condition": condition, "seed": seed, "drug": drug,
                    "supported": values["evidence_supported"], "auc": values["auc"],
                    "aupr": values["aupr"], "mean_gate": values.get("mean_gate", np.nan),
                    "n": values["n"],
                })
    seeds = pd.DataFrame(seed_rows)
    drugs = pd.DataFrame(drug_rows)
    seeds.to_csv(output / "seed_metrics.csv", index=False)

    summary = (seeds.groupby("condition", as_index=False)
               .agg(macro_auc=("macro_auc", "mean"), macro_auc_sd=("macro_auc", "std"),
                    supported_macro_auc=("supported_macro_auc", "mean"),
                    unsupported_macro_auc=("unsupported_macro_auc", "mean"),
                    pooled_auc=("pooled_auc", "mean"), bce=("bce", "mean"), aupr=("aupr", "mean")))
    summary.to_csv(output / "condition_summary.csv", index=False)

    drug_summary = (drugs.groupby(["condition", "drug", "supported"], as_index=False)
                    .agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
                         aupr_mean=("aupr", "mean"), mean_gate=("mean_gate", "mean"), n=("n", "mean")))
    pivot = drug_summary.pivot(index=["drug", "supported"], columns="condition", values="auc_mean").reset_index()
    for control in CONDITIONS[1:]:
        pivot[f"observed_minus_{control}"] = pivot["observed"] - pivot[control]
    pivot.to_csv(output / "per_drug_comparisons.csv", index=False)
    coverage_path = Path("checkpoints/drug_conditioned_evidence_audit/threshold_coverage.csv")
    coverage_utility = None
    target_rho = target_p = pathway_rho = pathway_p = float("nan")
    if coverage_path.exists():
        coverage = pd.read_csv(coverage_path)
        coverage = coverage[np.isclose(coverage.threshold, 0.9)].copy()
        coverage["key"] = coverage.drug_name.str.casefold()
        coverage_utility = pivot[pivot.supported].copy()
        coverage_utility["key"] = coverage_utility.drug.str.casefold()
        coverage_utility = coverage_utility.merge(
            coverage[["key", "targets", "pathways"]], on="key", how="left"
        )
        target_rho, target_p = spearmanr(
            coverage_utility.targets, coverage_utility.observed_minus_zero
        )
        pathway_rho, pathway_p = spearmanr(
            coverage_utility.pathways, coverage_utility.observed_minus_zero
        )
        coverage_utility.to_csv(output / "coverage_utility.csv", index=False)

    paired_rows = []
    observed = seeds[seeds.condition == "observed"].sort_values("seed")
    for control in CONDITIONS[1:]:
        other = seeds[seeds.condition == control].sort_values("seed")
        for metric in ("macro_auc", "supported_macro_auc", "unsupported_macro_auc", "bce"):
            delta = observed[metric].to_numpy() - other[metric].to_numpy()
            low, high = bootstrap_ci(delta)
            nonzero = delta[np.abs(delta) > 1e-12]
            paired_rows.append({
                "comparison": f"observed-minus-{control}", "metric": metric,
                "mean_delta": delta.mean(), "ci_low": low, "ci_high": high,
                "wins": int((delta > 0).sum()), "n": len(delta),
                "wilcoxon_p": float(wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0,
            })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(output / "paired_comparisons.csv", index=False)

    lines = [
        "# Tier-2 conditioned held-out result", "",
        "| Condition | Macro-AUC | Supported macro-AUC | Unsupported macro-AUC | BCE |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        value = summary[summary.condition == condition].iloc[0]
        lines.append(f"| {condition} | {value.macro_auc:.4f} | {value.supported_macro_auc:.4f} | "
                     f"{value.unsupported_macro_auc:.4f} | {value.bce:.4f} |")
    lines += ["", "| Control | Supported delta (95% CI) | Wins | Overall delta |",
              "|---|---:|---:|---:|"]
    for control in CONDITIONS[1:]:
        subset = paired[paired.comparison == f"observed-minus-{control}"]
        supported = subset[subset.metric == "supported_macro_auc"].iloc[0]
        overall = subset[subset.metric == "macro_auc"].iloc[0]
        lines.append(f"| {control} | {supported.mean_delta:+.4f} "
                     f"[{supported.ci_low:+.4f}, {supported.ci_high:+.4f}] | "
                     f"{int(supported.wins)}/5 | {overall.mean_delta:+.4f} |")
    lines += [
        "",
        f"Across the eight supported drugs, target count versus observed-minus-zero utility has exploratory Spearman rho={target_rho:.3f}, p={target_p:.3f}; pathway count rho={pathway_rho:.3f}, p={pathway_p:.3f}.",
        "",
        "The feasibility gate requires observed to beat zero and both shuffles in the supported stratum. Five seeds are used only for directional development decisions.",
    ]
    report = "\n".join(lines)
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
