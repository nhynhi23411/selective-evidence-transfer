# -*- coding: utf-8 -*-
"""Per-drug evidence utility on the 84-drug cohort.

The paper measures utility on eight supported drugs, which is too few to say
whether coverage predicts it. This recomputes the same quantity over the 81
drugs that carry evidence in the larger cohort and tests the prediction
directly.

Usage:
    python paper_analysis/utility_at_scale.py
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent


def load_utility(root: Path, treatment: str, control: str) -> dict[str, list[float]]:
    cells: dict[tuple[str, int, int], dict[str, dict]] = {}
    for method in (control, treatment):
        for fold in range(4):
            path = root / method / f"fold_{fold}.results.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for run in payload["runs"]:
                seed = run.get("seed", run.get("train_seed"))
                for drug, value in run["metrics"]["per_drug"].items():
                    cells.setdefault((drug, fold, seed), {})[method] = value
    utility: dict[str, list[float]] = {}
    for (drug, _fold, _seed), methods in cells.items():
        if control in methods and treatment in methods and methods[treatment].get("evidence_supported"):
            utility.setdefault(drug, []).append(methods[treatment]["auc"] - methods[control]["auc"])
    return utility


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
                        default=Path("checkpoints/pretrained_pair_cv_repeats_80drug"))
    parser.add_argument("--treatment", default="unnormalized")
    parser.add_argument("--control", default="zero")
    parser.add_argument("--scaleup", type=Path, default=HERE / "evidence_scaleup.csv")
    parser.add_argument("--ic50-nm", default="1605")
    parser.add_argument("--tanimoto", default="0.9")
    parser.add_argument("--harm-threshold", type=float, default=0.01)
    parser.add_argument("--out", type=Path, default=HERE.parent / "tables/utility_at_scale.tex")
    args = parser.parse_args()

    utility = load_utility(args.root, args.treatment, args.control)
    if not utility:
        raise SystemExit(f"no paired results under {args.root}")
    means = {drug: st.mean(values) for drug, values in utility.items()}

    with open(args.scaleup, newline="", encoding="utf-8") as handle:
        coverage = {
            row["drug"].strip().casefold(): int(row["q"])
            for row in csv.DictReader(handle)
            if row["ic50_nm"] == args.ic50_nm and row["tanimoto"] == args.tanimoto
        }
    paired = [(coverage[d.casefold()], means[d]) for d in means if d.casefold() in coverage]
    rho, pvalue = spearmanr([x for x, _ in paired], [y for _, y in paired])

    values = sorted(means.values())
    harmed = [d for d, v in means.items() if v < -args.harm_threshold]
    helped = [d for d, v in means.items() if v > args.harm_threshold]

    print(f"drugs with utility: {len(means)}")
    print(f"mean {st.mean(values):+.4f}  median {st.median(values):+.4f}  sd {st.pstdev(values):.4f}")
    print(f"range {values[0]:+.4f} .. {values[-1]:+.4f}")
    print(f"harmed (< -{args.harm_threshold}): {len(harmed)}   "
          f"helped (> +{args.harm_threshold}): {len(helped)}   "
          f"near zero: {len(means) - len(harmed) - len(helped)}")
    print(f"coverage vs utility: Spearman rho={rho:+.4f}, p={pvalue:.4f}, n={len(paired)}")
    worst = sorted(means, key=means.get)[:5]
    print("worst:", [(d, round(means[d], 4)) for d in worst])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabular}{lr}", r"\toprule",
        r"Quantity & Value \\", r"\midrule",
        f"Drugs with measured utility & {len(means)} \\\\",
        f"Mean utility & ${st.mean(values):+.4f}$ \\\\",
        f"Median utility & ${st.median(values):+.4f}$ \\\\",
        f"Range & ${values[0]:+.4f}$ to ${values[-1]:+.4f}$ \\\\",
        f"Drugs harmed by more than {args.harm_threshold:g} AUC & {len(harmed)} \\\\",
        f"Drugs helped by more than {args.harm_threshold:g} AUC & {len(helped)} \\\\",
        f"Coverage--utility Spearman $\\rho$ & ${rho:+.3f}$ ($p={pvalue:.3f}$) \\\\",
        r"\bottomrule", r"\end{tabular}",
    ]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
