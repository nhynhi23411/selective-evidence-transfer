# -*- coding: utf-8 -*-
"""Build a real Tier-2 (DepMap cell-line) CSV. DeepSADR's repo has real
response labels + drug SMILES but NOT the gene expression matrix (their own
DataLoader.py references data/Cell/cell_feature.csv, which is absent from
the repo -- confirmed via GitHub's API, not just a clone artifact). This
script pulls the missing piece from DepMap's own public release instead and
joins everything together, restricted to the drug subset DeepSADR's
pretraining stage actually uses (the Cell/Patient drug-name intersection,
case-insensitive) -- using all 386 Cell-side drugs instead balloons the
output to ~5.7GB of mostly-duplicated expression vectors for no benefit.

Prerequisites:
    git clone --depth 1 https://github.com/ZYPssss/DeepSADR deepsadr_repo

    # DepMap 24Q4 Public (Figshare, free, no login -- later releases moved
    # off Figshare behind a bot-gated portal, so this is the newest one
    # that's easily scriptable):
    curl -L -o depmap_expression_full.csv \\
        https://ndownloader.figshare.com/files/51065489
    # ~507MB; if your connection is slow, curl -C - resumes a partial file.

Usage:
    python scripts/build_real_tier2_csv.py
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

GENE_COL_RE = re.compile(r"^(.*)\s\(\d+\)$")  # DepMap columns look like "TSPAN6 (7105)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deepsadr-dir", default="deepsadr_repo")
    parser.add_argument("--depmap-expression", default="depmap_expression_full.csv",
                         help="OmicsExpressionProteinCodingGenesTPMLogp1.csv from DepMap 24Q4 Public")
    parser.add_argument("--out", default="data_real/tier2_cell_line.csv")
    args = parser.parse_args()

    deepsadr = Path(args.deepsadr_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) target gene panel: same 1,426 genes as patients.csv, so Tier2/Tier3 line up
    with open(deepsadr / "data/Patient/patients.csv", encoding="utf-8") as f:
        target_genes = set(next(csv.reader(f))[1:])
    print(f"{len(target_genes)} target genes (from patients.csv)")

    # 2) drug name -> SMILES (Cell side), restricted to the Cell/Patient drug-name
    # intersection (case-insensitive) -- this is DeepSADR's actual pretraining scope
    with open(deepsadr / "data/Cell/drugs_Smiles.csv", encoding="utf-8") as f:
        cell_drug_smiles = {row["Name"].strip(): (row.get("Csmiles") or row.get("Ismiles"))
                             for row in csv.DictReader(f)}
    with open(deepsadr / "data/Patient/drugs_Smiles.csv", encoding="utf-8") as f:
        patient_drug_names_lower = {row["Name"].strip().lower() for row in csv.DictReader(f)}
    pretrain_drugs = {name for name in cell_drug_smiles if name.lower() in patient_drug_names_lower}
    print(f"{len(pretrain_drugs)} drugs in common between Cell and Patient (pretraining scope): "
          f"{sorted(pretrain_drugs)}")

    # 3) response rows, restricted to pretrain_drugs
    with open(deepsadr / "data/Cell/DC_response.csv", encoding="utf-8") as f:
        dc_rows = [r for r in csv.DictReader(f) if r["DRUG_NAME"].strip() in pretrain_drugs]
    needed_cell_lines = set(r["COSMIC_ID"] for r in dc_rows)
    print(f"{len(dc_rows)} response rows (pretraining-drug subset), {len(needed_cell_lines)} unique cell lines needed")

    # 4) stream the big expression file, keep only needed cell lines + target genes
    # NOTE despite the "COSMIC_ID" column name, DeepSADR's cell-line ids (e.g.
    # ACH-001711) are already DepMap ModelIDs -- confirmed 680/680 match DepMap
    # 24Q4's Model.csv directly, no id translation needed.
    expr_path = Path(args.depmap_expression)
    with open(expr_path, encoding="utf-8") as f:
        header = next(csv.reader(f))
    gene_cols_idx, matched_genes = [], set()
    for i, col in enumerate(header[1:], start=1):
        m = GENE_COL_RE.match(col)
        symbol = m.group(1) if m else col
        if symbol in target_genes:
            gene_cols_idx.append((i, symbol))
            matched_genes.add(symbol)
    print(f"{len(gene_cols_idx)} of {len(target_genes)} target genes found as columns in DepMap expression file")

    expr_by_cell_line = {}
    with open(expr_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            cl = row[0]
            if cl in needed_cell_lines:
                expr_by_cell_line[cl] = {sym: row[i] for i, sym in gene_cols_idx}
    print(f"{len(expr_by_cell_line)} of {len(needed_cell_lines)} needed cell lines found in DepMap expression file")

    # 5) write final Tier-2 CSV
    gene_col_names = sorted(matched_genes)
    n_written = 0
    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["cell_line_id", "drug_name", "drug_smiles", "z_score", "response"] +
                         [f"gene_{g}" for g in gene_col_names])
        for row in dc_rows:
            cl, drug = row["COSMIC_ID"], row["DRUG_NAME"].strip()
            if cl not in expr_by_cell_line:
                continue
            smi = cell_drug_smiles.get(drug)
            if not smi:
                continue
            expr = expr_by_cell_line[cl]
            writer.writerow([cl, drug, smi, row["Z_SCORE"], row["drug_response"]] +
                             [expr.get(g, "") for g in gene_col_names])
            n_written += 1

    print(f"wrote {n_written} rows, {len(gene_col_names)} genes to {out_path}")


if __name__ == "__main__":
    main()
