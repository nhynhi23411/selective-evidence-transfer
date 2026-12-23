# -*- coding: utf-8 -*-
"""Convert data_real/tier1_binding_quadruplets.csv (trident_key, smiles, text,
hta, protein_seq, protein_id, target_name, ic50_nm) into the schema
b2bnet.data.tier1_dataset.BindingDBQuadrupletDataset expects (smiles, text,
hta, protein_seq, protein_id, ic50_class), discretizing IC50 (nM) into 3
classes by empirical tertiles of the real data (effective / medium /
ineffective), matching GRAM-DTI's 3-class IC50 formulation (exact
thresholds not published in the paper, so these are re-derived from the
real distribution rather than guessed round numbers).
"""
from __future__ import annotations

import argparse
import csv

csv.field_size_limit(2**28)

# Empirical tertiles from the real 58,967-row quadruplet set (24,365 with IC50).
LOW_THRESH_NM = 1605.0
HIGH_THRESH_NM = 30000.0


def discretize(ic50_str: str) -> int:
    v = ic50_str.strip()
    if not v:
        return -1
    try:
        val = float(v.replace(">", "").replace("<", ""))
    except ValueError:
        return -1
    if val < LOW_THRESH_NM:
        return 0  # effective
    if val < HIGH_THRESH_NM:
        return 1  # medium
    return 2  # ineffective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-csv", default="data_real/tier1_binding_quadruplets.csv")
    parser.add_argument("--out", default="data_real/tier1_training.csv")
    args = parser.parse_args()

    class_counts = [0, 0, 0, 0]  # 0,1,2,-1
    with open(args.in_csv, encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(["smiles", "text", "hta", "protein_seq", "protein_id", "ic50_class"])
        n = 0
        for row in reader:
            cls = discretize(row["ic50_nm"])
            class_counts[cls] += 1
            writer.writerow([row["smiles"], row["text"], row["hta"], row["protein_seq"],
                              row["protein_id"], cls])
            n += 1

    print(f"wrote {n} rows to {args.out}")
    print(f"class counts: effective={class_counts[0]} medium={class_counts[1]} "
          f"ineffective={class_counts[2]} no_label={class_counts[3]}")


if __name__ == "__main__":
    main()
