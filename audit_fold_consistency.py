"""Independent fold/drug-membership audit for the tables in the ICLR package.

Checks, for every protocol and every fold, that all methods compared in the
same table (a) test on the same drug set, (b) agree on which drugs are
evidence-supported, and (c) agree on the row count per drug (a proxy for
testing the same rows, since row-level indices are not stored in the saved
per-drug summaries). Also checks that held-out-drug folds partition all 22
drugs with no drug tested twice. This extends, rather than replaces, the
per-run identity checks already inside analyze_advisor_revision.py.
"""
from pathlib import Path
import json
import argparse

BASE = Path(__file__).resolve().parent

PROTOCOLS = [
    ("heldout3", "pretrained_pair_cv_repeats", range(50, 53),
     ["zero", "adaptive_zero", "static", "concat", "attention",
      "unnormalized", "ood_abstention", "provenance", "selectivenet"]),
    ("scaffold3", "pretrained_pair_scaffold_cv/results", range(50, 53),
     ["zero", "static", "concat", "attention", "unnormalized", "ood_abstention", "provenance"]),
    ("scaffold8", "pretrained_pair_scaffold_cv/results", range(50, 58),
     ["zero", "ood_abstention"]),
]


def main() -> None:
    global BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=BASE)
    args = parser.parse_args()
    BASE = args.project_root.resolve()
    problems = []
    all_heldout_drugs = set()
    for protocol, folder, seeds, methods in PROTOCOLS:
        root = BASE / "checkpoints" / folder
        for fold in range(4):
            reference = None
            for method in methods:
                p = root / method / f"fold_{fold}.results.json"
                payload = json.loads(p.read_text())
                by_seed = {r["train_seed"]: r["metrics"] for r in payload["runs"]}
                if len(by_seed) != len(payload['runs']):
                    problems.append(f'{protocol} fold{fold} {method}: duplicate seeds')
                for seed in seeds:
                    if seed not in by_seed:
                        problems.append(f"{protocol} fold{fold} {method} missing seed {seed}")
                        continue
                    per_drug = by_seed[seed]["per_drug"]
                    drugs = frozenset(per_drug.keys())
                    supported = frozenset(d for d, v in per_drug.items() if v["evidence_supported"])
                    rows = tuple(sorted((d, v["n"]) for d, v in per_drug.items()))
                    signature = (drugs, supported, rows)
                    if reference is None:
                        reference = signature
                    elif signature != reference:
                        if signature[0] != reference[0]:
                            problems.append(f"{protocol} fold{fold} {method} seed{seed}: drug set differs from reference")
                        if signature[1] != reference[1]:
                            problems.append(f"{protocol} fold{fold} {method} seed{seed}: supported-drug set differs from reference")
                        if signature[2] != reference[2]:
                            problems.append(f"{protocol} fold{fold} {method} seed{seed}: per-drug row counts differ from reference")
                    if protocol == "heldout3" and method == "zero" and seed == seeds[0]:
                        overlap = all_heldout_drugs & drugs
                        if overlap:
                            problems.append(f"heldout3 fold{fold}: drug(s) {overlap} already seen in an earlier fold")
                        all_heldout_drugs |= drugs

    if len(all_heldout_drugs) != 22:
        problems.append(f'Expected 22 distinct held-out drugs, got {len(all_heldout_drugs)}')
    if problems:
        print(f"FOUND {len(problems)} ISSUE(S):")
        for x in problems:
            print(" -", x)
        raise SystemExit(1)
    else:
        print("No inconsistencies found: every method/seed within each protocol and fold "
              "tests the same drug set, the same supported-drug flags, and the same "
              "per-drug row counts as the reference (zero) run, and held-out-drug folds "
              "partition drugs with no repeats.")
        print(f"Total distinct drugs covered across held-out-drug folds: {len(all_heldout_drugs)}")


if __name__ == "__main__":
    main()
