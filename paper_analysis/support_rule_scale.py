# -*- coding: utf-8 -*-
"""Does the support rule still select anything at 80-drug scale?

The paper's rule is tau = max_{d in S_train} q(d) and A(d) = 1[0 < q(d) <= tau].
On the 22-drug cohort this abstains for the drugs whose coverage exceeds every
training drug's. This script re-evaluates the same rule over the 80 drugs that
have pathway evidence, using the fold assignment the CV suite uses, and reports
how often it actually fires.

Usage:
    python paper_analysis/support_rule_scale.py
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def coverage_from_audit(path: Path) -> dict[str, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(item["drug_name"]).casefold(): len(item["pathways"]) for item in payload.values()}


def coverage_from_scaleup(path: Path, ic50: str, tanimoto: str) -> dict[str, int]:
    with open(path, newline="", encoding="utf-8") as handle:
        return {
            row["drug"].strip().casefold(): int(row["q"])
            for row in csv.DictReader(handle)
            if row["ic50_nm"] == ic50 and row["tanimoto"] == tanimoto and int(row["q"]) > 0
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path,
                        default=Path("checkpoints/drug_conditioned_evidence_audit_80drug/"
                                     "drug_conditioned_positive_evidence.json"))
    parser.add_argument("--scaleup", type=Path, default=HERE / "evidence_scaleup.csv")
    parser.add_argument("--ic50-nm", default="1605")
    parser.add_argument("--tanimoto", default="0.9")
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--fold-seed", type=int, default=20260822)
    parser.add_argument("--out", type=Path, default=HERE.parent / "tables/support_rule_scale.tex")
    args = parser.parse_args()

    cohorts = {}
    if args.audit.exists():
        cohorts["Audited cohort"] = coverage_from_audit(args.audit)
    cohorts["Evidence scale-up"] = coverage_from_scaleup(args.scaleup, args.ic50_nm, args.tanimoto)

    rows = []
    for label, coverage in cohorts.items():
        drugs = sorted(coverage)
        rng = random.Random(args.fold_seed)
        shuffled = drugs[:]
        rng.shuffle(shuffled)
        folds = [shuffled[index::args.n_folds] for index in range(args.n_folds)]
        fired = tested = 0
        taus = []
        for index, held in enumerate(folds):
            train = [drug for other, group in enumerate(folds) if other != index for drug in group]
            tau = max(coverage[drug] for drug in train)
            taus.append(tau)
            fired += sum(1 for drug in held if 0 < coverage[drug] <= tau)
            tested += len(held)
        rows.append({
            "cohort": label,
            "drugs": len(drugs),
            "max_q": max(coverage.values()),
            "tau_per_fold": taus,
            "fires": fired,
            "tested": tested,
            "fire_rate": fired / tested if tested else 0.0,
        })

    for row in rows:
        print(f"{row['cohort']}: {row['drugs']} drugs, max q={row['max_q']}, "
              f"tau per fold={row['tau_per_fold']}, rule fires {row['fires']}/{row['tested']} "
              f"({100 * row['fire_rate']:.0f}%)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Cohort & Drugs & $\max q$ & Rule fires & Abstains \\", r"\midrule",
    ]
    for row in rows:
        lines.append(f"{row['cohort']} & {row['drugs']} & {row['max_q']} & "
                     f"{row['fires']}/{row['tested']} & {row['tested'] - row['fires']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
