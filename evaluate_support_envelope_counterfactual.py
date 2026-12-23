"""Evaluate a training-only multivariate evidence-support envelope without retraining."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from b2bnet.data.tier2_dataset import CellLineDataset
from b2bnet.eval.metrics import auc_aupr
from evaluate_stage2_fixed_corruption import corrupt
from train_stage2 import heldout_drug_fold_indices


ROOT = Path("checkpoints/pretrained_pair_fixed_corruption/full_4fold_3seed")
MARGIN = 0.05


def features(item):
    active = item["coverage"] > 0
    if not bool(active.any()):
        return np.array([0.0, 0.0, 0.0])
    norms = item["bias"].norm(dim=1)[active]
    return np.array([float(active.sum()), float(norms.mean()), float(norms.std(unbiased=False))])


def envelope(clean_train):
    matrix = np.stack([features(item) for item in clean_train.values()])
    low, high = matrix.min(0), matrix.max(0)
    # Density is discrete and exact. Norm summaries receive a fixed numerical/
    # representation tolerance, specified without response outcomes.
    low[1:] = np.maximum(0.0, low[1:] * (1.0 - MARGIN))
    high[1:] = high[1:] * (1.0 + MARGIN)
    return low, high


def accepted(item, low, high):
    value = features(item)
    if value[0] == 0:
        return False
    return bool(np.all(value >= low) and np.all(value <= high))


def condition_evidence(observed, condition, seed):
    if condition == "observed":
        return observed
    if condition in {"zero", "drug_shuffle"}:
        return corrupt(observed, condition, 1.0, seed)
    mode, suffix = condition.rsplit("_", 1)
    return corrupt(observed, mode, int(suffix) / 100.0, seed)


def main() -> None:
    evidence_payload = torch.load(
        "checkpoints/pretrained_pair_evidence/evidence.pt", map_location="cpu", weights_only=False,
    )["evidence"]
    observed = {
        name: {"bias": item["bias"], "coverage": item["coverage"],
               "target_supported": bool(item.get("target_supported", False))}
        for name, item in evidence_payload.items()
    }
    supported_names = {name for name, item in observed.items() if item["target_supported"]}
    dataset = CellLineDataset("data_real/tier2_cell_line.csv")
    rows, decision_rows = [], []
    for fold in range(4):
        _, test_indices, heldout = heldout_drug_fold_indices(
            dataset, fold, 4, 20260822, supported_names,
        )
        test_names = [(dataset[i].drug_name or dataset[i].drug_smiles).strip().casefold()
                      for i in test_indices]
        heldout_supported = sorted(set(heldout) & supported_names)
        train_clean = {name: item for name, item in observed.items()
                       if item["target_supported"] and name not in heldout_supported}
        low, high = envelope(train_clean)
        payload = json.loads((ROOT / f"fold_{fold}.results.json").read_text(encoding="utf-8"))
        for run in payload["runs"]:
            conditions = run["result"]["conditions"]
            zero_predictions = np.asarray(conditions["zero"]["predictions"], dtype=float)
            labels = conditions["observed"]["labels"]
            corruption_seed = 20260822 + int(run["seed"])
            for condition, metric in conditions.items():
                current = np.asarray(metric["predictions"], dtype=float)
                current_evidence = condition_evidence(observed, condition, corruption_seed)
                decisions = {drug: accepted(current_evidence[drug], low, high)
                             for drug in heldout_supported}
                adjusted = current.copy()
                for index, drug in enumerate(test_names):
                    if drug in decisions and not decisions[drug]:
                        adjusted[index] = zero_predictions[index]
                aucs = []
                for drug in heldout_supported:
                    ids = [i for i, name in enumerate(test_names) if name == drug]
                    aucs.append(auc_aupr([labels[i] for i in ids], adjusted[ids].tolist())["auc"])
                    decision_rows.append({
                        "fold": fold, "seed": run["seed"], "condition": condition,
                        "drug": drug, "accepted": decisions[drug],
                        "density": features(current_evidence[drug])[0],
                        "norm_mean": features(current_evidence[drug])[1],
                        "norm_std": features(current_evidence[drug])[2],
                    })
                rows.append({
                    "fold": fold, "seed": run["seed"], "condition": condition,
                    "hard_supported_auc": metric["supported_macro_auc"],
                    "envelope_supported_auc": float(np.mean(aucs)),
                })
    frame, decisions = pd.DataFrame(rows), pd.DataFrame(decision_rows)
    summary = (frame.groupby("condition", as_index=False)
               .agg(hard_supported_auc=("hard_supported_auc", "mean"),
                    envelope_supported_auc=("envelope_supported_auc", "mean")))
    summary["envelope_minus_hard"] = summary.envelope_supported_auc - summary.hard_supported_auc
    frame.to_csv(ROOT / "support_envelope_runs.csv", index=False)
    decisions.to_csv(ROOT / "support_envelope_decisions.csv", index=False)
    summary.to_csv(ROOT / "support_envelope_summary.csv", index=False)
    priority = ["observed", "zero", "removal_025", "removal_050", "removal_075", "removal_100",
                "pathway_shuffle_100", "noise_100", "drug_shuffle"]
    lines = ["# Development audit: multivariate training-support envelope", "",
             "Counterfactual evaluation using existing fixed-checkpoint predictions. The envelope uses density plus active-pathway evidence-norm mean/std, with a fixed 5% norm tolerance. No response labels enter the support decision.", "",
             "| Condition | Density-only AUC | Envelope AUC | Envelope - density-only |",
             "|---|---:|---:|---:|"]
    for condition in priority:
        row = summary[summary.condition == condition].iloc[0]
        lines.append(f"| {condition} | {row.hard_supported_auc:.4f} | {row.envelope_supported_auc:.4f} | {row.envelope_minus_hard:+.4f} |")
    sor = decisions[(decisions.drug == "sorafenib") & decisions.condition.isin(priority)]
    accept = sor.groupby("condition").accepted.mean()
    lines += ["", "Sorafenib acceptance rate across three seeds: " + ", ".join(
        f"{condition}={accept.get(condition, float('nan')):.2f}" for condition in priority
    ), "", "This is a development counterfactual, not a final independent test. A real forward pass and a prespecified confirmation protocol are required before claiming improvement."]
    report = "\n".join(lines) + "\n"
    (ROOT / "SUPPORT_ENVELOPE_DEVELOPMENT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
