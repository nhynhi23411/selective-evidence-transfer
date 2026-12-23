# -*- coding: utf-8 -*-
"""Rebuild the 80-drug Tier-2 table from three small inputs.

The materialized table repeats each cell line's 1421-gene expression vector
once per (cell, drug) pair, so it is ~1.2GB -- too slow to upload to a remote
worker over a home connection. The inputs it is built from are ~17MB in total,
so this script reconstructs the table in place instead:

    data_real/cell_expression_matrix.csv      676 cells x 1421 genes (dedup)
    deepsadr_repo/data/Cell/DC_response.csv   225,781 response labels
    deepsadr_repo/data/Cell/drugs_Smiles.csv  386 drug SMILES

The drug cohort is the 80 drugs that have pathway evidence at the paper's
settings (IC50 <= 1000 nM, Tanimoto >= 0.9), read from the evidence scale-up
table. Output is byte-identical to the locally built version.

Usage:
    python scripts/build_tier2_80drug.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

csv.field_size_limit(10 ** 9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expression", default="data_real/cell_expression_matrix.csv")
    parser.add_argument("--response", default="deepsadr_repo/data/Cell/DC_response.csv")
    parser.add_argument("--smiles", default="deepsadr_repo/data/Cell/drugs_Smiles.csv")
    parser.add_argument("--scaleup", default="paper_analysis/evidence_scaleup.csv")
    parser.add_argument("--ic50-nm", default="1000")
    parser.add_argument("--tanimoto", default="0.9")
    parser.add_argument("--out", default="data_real/tier2_cell_line_80drug.csv")
    args = parser.parse_args()

    with open(args.scaleup, newline="", encoding="utf-8") as handle:
        cohort = {
            row["drug"].strip().casefold()
            for row in csv.DictReader(handle)
            if row["ic50_nm"] == args.ic50_nm
            and row["tanimoto"] == args.tanimoto
            and int(row["q"]) > 0
        }
    print(f"[build80] cohort: {len(cohort)} drugs with evidence", flush=True)

    # drugs_Smiles.csv is Name,iupac,Csmiles,Ismiles -- column 1 is a chemical
    # NAME, not a structure. data_real/tier2_cell_line.csv was built from
    # Csmiles (verified: 22/22 of its drugs match that column exactly), so use
    # the same one or the evidence pipeline would key on different structures.
    smiles: dict[str, str] = {}
    with open(args.smiles, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = str(row["Name"]).strip().casefold()
            value = str(row.get("Csmiles", "")).strip()
            if name and value:
                smiles.setdefault(name, value)

    expression: dict[str, list[str]] = {}
    with open(args.expression, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        genes = next(reader)[1:]
        for row in reader:
            expression[row[0]] = row[1:]
    print(f"[build80] expression: {len(expression)} cells x {len(genes)} genes", flush=True)

    header = ["cell_line_id", "drug_name", "drug_smiles", "z_score", "response"]
    header += [gene if gene.startswith("gene_") else f"gene_{gene}" for gene in genes]

    written = 0
    drugs_written: set[str] = set()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as out_handle:
        writer = csv.writer(out_handle)
        writer.writerow(header)
        with open(args.response, newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if not row or row[0] == "COSMIC_ID":
                    continue
                cell, drug = row[0], row[1].strip()
                key = drug.casefold()
                if key not in cohort or cell not in expression:
                    continue
                drug_smiles = smiles.get(key)
                if not drug_smiles:
                    continue
                writer.writerow([cell, drug, drug_smiles, row[2], row[3]] + expression[cell])
                written += 1
                drugs_written.add(key)

    print(f"[build80] wrote {written} rows for {len(drugs_written)} drugs -> {out_path}", flush=True)
    missing = sorted(cohort - drugs_written)
    if missing:
        print(f"[build80] WARNING no response rows for {len(missing)} drugs: {missing[:10]}", flush=True)


if __name__ == "__main__":
    main()
