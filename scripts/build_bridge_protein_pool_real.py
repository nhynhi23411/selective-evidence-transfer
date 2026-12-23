# -*- coding: utf-8 -*-
"""Build the real protein pool + protein->pathway mapping BRIDGE(.) needs,
reusing the accessions + real GO-based pathway matches already computed in
data_real/real_overlap_report.json (359 real BindingDB targets across the 5
drugs, cross-referenced to DeepSADR's real 13 pathway clusters). Only new
work here: fetch each accession's real sequence from UniProt (batched by
accession, not by slow name search) so Tier-1's encode_protein_domains has
something to embed.

Usage:
    python scripts/build_bridge_protein_pool_real.py
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA_REAL = Path("data_real")


def fetch_sequences(accessions: list[str], batch_size: int = 50) -> dict[str, str]:
    seqs = {}
    for i in range(0, len(accessions), batch_size):
        batch = accessions[i : i + batch_size]
        query = " OR ".join(f"accession:{a}" for a in batch)
        url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode({
            "query": query, "fields": "accession,sequence", "format": "json", "size": str(batch_size),
        })
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read())
                for r in data.get("results", []):
                    seqs[r["primaryAccession"]] = r.get("sequence", {}).get("value", "")
                break
            except Exception:
                time.sleep(3 * (attempt + 1))
        print(f"  fetched batch {i//batch_size+1}/{(len(accessions)-1)//batch_size+1}, "
              f"{len(seqs)} sequences so far", flush=True)
        time.sleep(0.5)
    return seqs


def main():
    report = json.loads((DATA_REAL / "real_overlap_report.json").read_text(encoding="utf-8"))

    protein_to_pathways_names: dict[str, list[str]] = {}
    accession_by_gene = {}
    for drug, d in report["drugs"].items():
        for t in d["targets"]:
            acc = t.get("uniprot")
            if not acc or not t.get("matched_clusters"):
                continue
            protein_to_pathways_names[acc] = t["matched_clusters"]
            accession_by_gene[acc] = t.get("gene")

    accessions = sorted(protein_to_pathways_names.keys())
    print(f"{len(accessions)} real accessions with >=1 real pathway match")

    seqs = fetch_sequences(accessions)
    print(f"{len(seqs)}/{len(accessions)} sequences fetched")

    cluster_names = list(report["clusters_go_count"].keys())
    name_to_idx = {name: i for i, name in enumerate(cluster_names)}

    protein_ids, protein_sequences, protein_to_pathways = [], {}, {}
    for acc in accessions:
        seq = seqs.get(acc)
        if not seq:
            continue
        protein_ids.append(acc)
        protein_sequences[acc] = seq
        protein_to_pathways[acc] = [name_to_idx[n] for n in protein_to_pathways_names[acc] if n in name_to_idx]

    out = {
        "cluster_names": cluster_names,
        "protein_ids": protein_ids,
        "protein_sequences": protein_sequences,
        "protein_to_pathways": protein_to_pathways,
    }
    (DATA_REAL / "bridge_protein_pool_real.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"saved {DATA_REAL / 'bridge_protein_pool_real.json'} with {len(protein_ids)} real proteins")


if __name__ == "__main__":
    main()
