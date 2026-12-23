"""Summarize aligned ablation results, paired statistics, and per-drug diagnostics."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from b2bnet.eval.significance import bootstrap_ci


def finite(values):
    return np.asarray([x for x in values if np.isfinite(x)], dtype=float)


def paired_stats(values, baseline, seed=0):
    a = np.asarray(values, dtype=float)
    b = np.asarray(baseline, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a[valid] - b[valid]
    if len(diff) == 0:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "p_two_sided": float("nan"), "wins": 0, "n": 0}
    low, high = bootstrap_ci(diff, seed=seed)
    try:
        p = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff, alternative="two-sided").pvalue)
    except ValueError:
        p = 1.0
    return {"delta": float(diff.mean()), "ci_low": low, "ci_high": high,
            "p_two_sided": p, "wins": int((diff > 0).sum()), "n": int(len(diff))}


def load_results(root: Path):
    loaded = {}
    for path in sorted(root.glob("*/results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        loaded[path.parent.name] = data
    return loaded


def markdown_table(frame: pd.DataFrame) -> str:
    """Dependency-free compact Markdown rendering for the generated report."""
    columns = list(frame.columns)
    rows = []
    for values in frame.itertuples(index=False, name=None):
        rows.append([f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in values])
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def assert_alignment(results, baseline_name):
    baseline = results[baseline_name]["seed_metrics"]
    problems = []
    for name, data in results.items():
        if len(data["seed_metrics"]) != len(baseline):
            problems.append(f"{name}: {len(data['seed_metrics'])} seeds vs {len(baseline)}")
            continue
        for seed, (current, reference) in enumerate(zip(data["seed_metrics"], baseline)):
            if current.get("test_patient_ids") != reference.get("test_patient_ids"):
                problems.append(f"{name}: test patient IDs differ at seed {seed}")
                break
            if current.get("test_labels") != reference.get("test_labels"):
                problems.append(f"{name}: test labels differ at seed {seed}")
                break
    if problems:
        raise ValueError("unaligned results:\n" + "\n".join(problems))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="checkpoints/ablation_v3")
    parser.add_argument("--baseline", default="no_binding")
    args = parser.parse_args()
    root = Path(args.root)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    results = load_results(root)
    if args.baseline not in results:
        raise FileNotFoundError(f"missing baseline results under {root / args.baseline}")
    assert_alignment(results, args.baseline)

    baseline_auc = results[args.baseline]["aucs"]
    summary_rows = []
    comparisons = {}
    for name, data in results.items():
        aucs = finite(data["aucs"])
        macro_auprs = finite([m.get("macro_aupr", float("nan")) for m in data["seed_metrics"]])
        stats = paired_stats(data["aucs"], baseline_auc, seed=20260821)
        summary_rows.append({
            "method": name,
            "n_seeds": len(aucs),
            "macro_auc_mean": aucs.mean(),
            "macro_auc_sd": aucs.std(ddof=1),
            "macro_aupr_mean": macro_auprs.mean(),
            "baseline_method": args.baseline,
            "delta_vs_baseline": stats["delta"],
            "delta_ci_low": stats["ci_low"],
            "delta_ci_high": stats["ci_high"],
            "wilcoxon_p_two_sided": stats["p_two_sided"],
            "wins_vs_baseline": stats["wins"],
        })
        comparisons[name] = stats
    summary = pd.DataFrame(summary_rows).sort_values("macro_auc_mean", ascending=False)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "paired_comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

    observed_auc = results["observed"]["aucs"] if "observed" in results else baseline_auc
    vs_observed_rows = []
    for name, data in results.items():
        stats = paired_stats(data["aucs"], observed_auc, seed=20260821)
        vs_observed_rows.append({"method": name, **stats})
    vs_observed = pd.DataFrame(vs_observed_rows).sort_values("delta", ascending=False)
    vs_observed.to_csv(out / "vs_observed.csv", index=False)

    gate_rows = []
    for name, data in results.items():
        gates = []
        by_drug = collections.defaultdict(list)
        for metrics in data["seed_metrics"]:
            for drug, gate in zip(metrics["test_drugs"], metrics.get("test_gate_values", [])):
                if gate is not None:
                    gates.append(gate)
                    by_drug[drug].append(float(np.mean(gate)))
        if not gates:
            continue
        gate_array = np.asarray(gates, dtype=float)
        pathway_means = gate_array.mean(axis=0)
        drug_means = [float(np.mean(values)) for values in by_drug.values()]
        gate_rows.append({
            "method": name,
            "gate_mean": float(gate_array.mean()),
            "gate_sd_all_values": float(gate_array.std()),
            "sample_mean_gate_sd": float(gate_array.mean(axis=1).std()),
            "pathway_mean_min": float(pathway_means.min()),
            "pathway_mean_max": float(pathway_means.max()),
            "drug_mean_min": min(drug_means),
            "drug_mean_max": max(drug_means),
        })
    gate_diagnostics = pd.DataFrame(gate_rows)
    if not gate_diagnostics.empty:
        gate_diagnostics = gate_diagnostics.sort_values("method")
    else:
        gate_diagnostics = pd.DataFrame(columns=[
            "method", "gate_mean", "gate_sd_all_values", "sample_mean_gate_sd",
            "pathway_mean_min", "pathway_mean_max", "drug_mean_min", "drug_mean_max",
        ])
    gate_diagnostics.to_csv(out / "gate_diagnostics.csv", index=False)

    drugs = sorted({drug for data in results.values() for m in data["seed_metrics"] for drug in m["per_drug"]})
    per_drug_rows = []
    baseline_metrics = results[args.baseline]["seed_metrics"]
    for name, data in results.items():
        for drug in drugs:
            auc = [m["per_drug"].get(drug, {}).get("auc", float("nan")) for m in data["seed_metrics"]]
            aupr = [m["per_drug"].get(drug, {}).get("aupr", float("nan")) for m in data["seed_metrics"]]
            base_auc = [m["per_drug"].get(drug, {}).get("auc", float("nan")) for m in baseline_metrics]
            stats = paired_stats(auc, base_auc, seed=20260821)
            gates = [m["per_drug"].get(drug, {}).get("mean_gate", float("nan")) for m in data["seed_metrics"]]
            per_drug_rows.append({
                "method": name,
                "drug": drug,
                "auc_mean": finite(auc).mean(),
                "auc_sd": finite(auc).std(ddof=1),
                "aupr_mean": finite(aupr).mean(),
                "baseline_method": args.baseline,
                "delta_auc_vs_baseline": stats["delta"],
                "delta_ci_low": stats["ci_low"],
                "delta_ci_high": stats["ci_high"],
                "p_two_sided": stats["p_two_sided"],
                "wins": stats["wins"],
                "mean_gate": finite(gates).mean() if len(finite(gates)) else float("nan"),
            })
    per_drug = pd.DataFrame(per_drug_rows).sort_values(["drug", "auc_mean"], ascending=[True, False])
    per_drug.to_csv(out / "per_drug.csv", index=False)

    lines = ["# Coverage/evidence ablation — aligned multi-seed report", "", "## Main results", "",
             markdown_table(summary), "", "## Controls compared with observed evidence", "",
             markdown_table(vs_observed), "", "## Gate diagnostics", "",
             markdown_table(gate_diagnostics), "", "## Per-drug diagnostics", "",
             markdown_table(per_drug), "",
             "All methods were verified to use identical test patient IDs and labels for every seed."]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"saved analysis to {out}")


if __name__ == "__main__":
    main()
