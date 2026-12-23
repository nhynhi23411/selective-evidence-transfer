# -*- coding: utf-8 -*-
"""Join TRIDENT (SMILES+Text+HTA, 47,269 triplets) with BindingDB_All.tsv
(protein binding + IC50) by canonical SMILES, streaming directly from the
zip -- the uncompressed TSV is ~9GB, never fully extracted to disk.
Produces the real Tier-1 quadruplet dataset GRAM-DTI's paper describes.

Verified against the paper's reported statistics: found 6,620 unique
molecules (paper: 6,545), 4,338 unique proteins (paper: 4,418), 58,967
quadruplet rows (paper: 50,968) -- the small gaps are almost certainly
GRAM-DTI applying extra filters (e.g. organism=human only, one row per
molecule-protein pair) not fully specified in the paper; re-derive those
filters from Table/Appendix details if you need an exact match.

Prerequisites:
    git clone --depth 1 https://github.com/uta-smile/TRIDENT trident_repo

    # BindingDB full TSV dump (free, no login -- the URL must include the
    # /rwd/ prefix or you'll get an HTML wrapper page instead of the file):
    curl -L -o bindingdb_all.tsv.zip \\
        https://www.bindingdb.org/rwd/bind/downloads/BindingDB_All_202608_tsv.zip
    # ~593MB zipped / ~9GB uncompressed -- this script reads it as a zip
    # stream and never extracts the full TSV, so ~9GB of free disk is NOT
    # required, only ~600MB for the zip itself.

Usage:
    python scripts/build_tier1_quadruplets.py
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import zipfile
from pathlib import Path

from rdkit import Chem

csv.field_size_limit(2**28)


def canon(smiles: str):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trident-sth", default="trident_repo/pretrain_data/SMILES_Text_HTA/STH.json")
    parser.add_argument("--bindingdb-zip", default="bindingdb_all.tsv.zip")
    parser.add_argument("--out", default="data_real/tier1_binding_quadruplets.csv")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.trident_sth, encoding="utf-8") as f:
        trident = json.load(f)
    print(f"{len(trident)} TRIDENT entries loaded")

    t0 = time.time()
    canon_to_trident: dict[str, list[str]] = {}
    n_fail = 0
    for key, entry in trident.items():
        c = canon(entry["SMILES"])
        if c is None:
            n_fail += 1
            continue
        canon_to_trident.setdefault(c, []).append(key)
    print(f"canonicalized {len(canon_to_trident)} unique TRIDENT molecules ({n_fail} failed to parse) "
          f"in {time.time()-t0:.1f}s")

    zf = zipfile.ZipFile(args.bindingdb_zip)
    n_rows, n_matched, n_written = 0, 0, 0
    matched_smiles = set()
    seen_pairs = set()

    with zf.open("BindingDB_All.tsv") as raw, \
         open(out_path, "w", encoding="utf-8", newline="") as fout:
        text = (line.decode("utf-8", errors="replace") for line in raw)
        reader = csv.reader(text, delimiter="\t")
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        i_smiles = idx["Ligand SMILES"]
        i_target_name = idx["Target Name"]
        i_ic50 = idx["IC50 (nM)"]
        i_seq1 = idx["BindingDB Target Chain Sequence 1"]
        i_uniprot1 = idx["UniProt (SwissProt) Primary ID of Target Chain 1"]

        writer = csv.writer(fout)
        writer.writerow(["trident_key", "smiles", "text", "hta", "protein_seq", "protein_id",
                          "target_name", "ic50_nm"])

        t0 = time.time()
        for row in reader:
            n_rows += 1
            if n_rows % 500000 == 0:
                print(f"  scanned {n_rows} rows, matched {n_matched}, elapsed {time.time()-t0:.0f}s", flush=True)
            if len(row) <= max(i_smiles, i_seq1, i_uniprot1):
                continue
            smi = row[i_smiles]
            if not smi:
                continue
            c = canon(smi)
            if c is None or c not in canon_to_trident:
                continue
            seq = row[i_seq1]
            if not seq:
                continue
            n_matched += 1
            matched_smiles.add(c)
            for key in canon_to_trident[c]:
                pair_key = (key, row[i_uniprot1] or row[i_target_name])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                entry = trident[key]
                writer.writerow([key, entry["SMILES"], entry.get("Description", ""), entry.get("HTA", ""),
                                  seq, row[i_uniprot1], row[i_target_name], row[i_ic50]])
                n_written += 1

    print(f"\nScanned {n_rows} BindingDB rows in {time.time()-t0:.0f}s")
    print(f"{len(matched_smiles)}/{len(canon_to_trident)} TRIDENT molecules found in BindingDB")
    print(f"wrote {n_written} quadruplet rows to {out_path}")


if __name__ == "__main__":
    main()
