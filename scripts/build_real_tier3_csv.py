# -*- coding: utf-8 -*-
"""Build a real Tier-3 (TCGA patient) CSV from DeepSADR's bundled data,
matching b2bnet.data.tier3_dataset.PatientDataset's expected schema:
drug_smiles, response, gene_<id>, gene_<id>, ...

Prerequisite:
    git clone --depth 1 https://github.com/ZYPssss/DeepSADR deepsadr_repo
(run from the repo root, or pass --deepsadr-dir)

Usage:
    python scripts/build_real_tier3_csv.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

TARGET_DRUGS = ["Fluorouracil", "Temozolomide", "Sorafenib", "Gemcitabine", "Cisplatin"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deepsadr-dir", default="deepsadr_repo")
    parser.add_argument("--out", default="data_real/tier3_patient.csv")
    parser.add_argument(
        "--metadata",
        default=None,
        help="Optional patient metadata CSV produced by fetch_gdc_cancer_metadata.py.",
    )
    parser.add_argument(
        "--tcga-only",
        action="store_true",
        help="Keep only patients with a GDC-backed cancer_type (requires --metadata).",
    )
    args = parser.parse_args()

    if args.tcga_only and not args.metadata:
        parser.error("--tcga-only requires --metadata")

    deepsadr = Path(args.deepsadr_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(deepsadr / "data/Patient/drugs_Smiles.csv", encoding="utf-8") as f:
        drug_smiles = {row["Name"].strip(): (row.get("Csmiles") or row.get("Ismiles"))
                       for row in csv.DictReader(f)}

    with open(deepsadr / "data/Patient/patients.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        gene_cols = [c for c in reader.fieldnames if c != "Sample"]
        patient_expr = {row["Sample"]: row for row in reader}

    print(f"{len(drug_smiles)} drugs with SMILES, {len(patient_expr)} patients with expression, "
          f"{len(gene_cols)} genes")

    n_written, n_skipped_no_expr = 0, 0
    per_drug_count = {d: 0 for d in TARGET_DRUGS}
    patient_metadata = {}
    if args.metadata:
        with open(args.metadata, encoding="utf-8") as f:
            patient_metadata = {row["patient_id"]: row for row in csv.DictReader(f)}

    with open(deepsadr / "data/Patient/DP_response.csv", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        metadata_cols = ["cancer_type", "metadata_source"] if args.metadata else []
        writer.writerow(
            ["patient_id", "drug_name", "drug_smiles", "response"]
            + metadata_cols
            + [f"gene_{g}" for g in gene_cols]
        )
        for row in reader:
            drug = row["DRUG_NAME"].strip()
            if drug not in TARGET_DRUGS:
                continue
            pid = row["Patient"].strip()
            if pid not in patient_expr:
                n_skipped_no_expr += 1
                continue
            metadata = patient_metadata.get(pid, {})
            if args.tcga_only and not metadata.get("cancer_type"):
                continue
            smi = drug_smiles.get(drug)
            if not smi:
                continue
            expr_row = patient_expr[pid]
            metadata_values = (
                [metadata.get("cancer_type", ""), metadata.get("metadata_source", "")]
                if args.metadata
                else []
            )
            writer.writerow(
                [pid, drug, smi, row["response"]]
                + metadata_values
                + [expr_row[g] for g in gene_cols]
            )
            n_written += 1
            per_drug_count[drug] += 1

    print(f"wrote {n_written} rows to {out_path}")
    print(f"skipped {n_skipped_no_expr} rows (patient had response but no expression profile in patients.csv)")
    print("per-drug counts (>=20 required for fine-tuning per paper):", per_drug_count)


if __name__ == "__main__":
    main()
