# -*- coding: utf-8 -*-
"""Real Stage-0 protein->pathway cross-reference: for every unique BindingDB
protein target name across the 5 drugs (data_real/bindingdb_5drugs.json),
look up its real GO annotation via UniProt's REST API, then check which of
DeepSADR's actual ENRICH() pathway clusters (data_real/deepsadr_pathway_clusters.csv)
share a GO id with it. Writes data_real/real_overlap_report.json.

Takes ~10-15 minutes for ~360 unique target names due to UniProt rate
limiting (0.35s between calls, exponential backoff retries).

Usage:
    python scripts/build_real_overlap_report.py
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA_REAL = Path(__file__).resolve().parent.parent / "data_real"
GO_ID_RE = re.compile(r"GO:\d{7}")


def load_pathway_clusters(path: Path) -> dict[str, list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    clusters = {}
    for line in lines[1:]:
        if ">" not in line:
            continue
        name, terms = line.split(">", 1)
        clusters[name] = [t.strip().strip('"') for t in terms.split(";")]
    return clusters


def cluster_go_ids(clusters: dict[str, list[str]]) -> dict[str, set[str]]:
    return {name: set().union(*(set(GO_ID_RE.findall(t)) for t in terms)) if terms else set()
            for name, terms in clusters.items()}


def uniprot_lookup(name: str, tries: int = 3) -> dict | None:
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode({
        "query": f'protein_name:"{name}" AND organism_id:9606 AND reviewed:true',
        "fields": "accession,gene_names,go_p",
        "format": "json",
        "size": "1",
    })
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read())
            results = data.get("results", [])
            if not results:
                return None
            r = results[0]
            gene = r.get("genes", [{}])[0].get("geneName", {}).get("value", "?")
            return {
                "accession": r.get("primaryAccession"),
                "gene": gene,
                "go_ids": sorted(set(GO_ID_RE.findall(json.dumps(r)))),
            }
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def main():
    bdb = json.loads((DATA_REAL / "bindingdb_5drugs.json").read_text(encoding="utf-8"))
    clusters = load_pathway_clusters(DATA_REAL / "deepsadr_pathway_clusters.csv")
    cluster_gos = cluster_go_ids(clusters)
    all_pathway_go_ids = set().union(*cluster_gos.values()) if cluster_gos else set()
    print(f"Loaded {len(clusters)} DeepSADR pathway clusters, "
          f"{len(all_pathway_go_ids)} unique GO ids across all clusters")

    drug_targets, all_target_names = {}, set()
    for drug, data in bdb.items():
        affs = data.get("getLindsByUniprotResponse", {}).get("bdb.affinities", [])
        names = sorted(set(a.get("bdb.target", "") for a in affs if a.get("bdb.target")))
        drug_targets[drug] = names
        all_target_names |= set(names)

    print(f"{len(all_target_names)} unique protein target names across all 5 drugs -- querying UniProt...")

    uniprot_cache = {}
    for i, name in enumerate(sorted(all_target_names)):
        info = uniprot_lookup(name)
        uniprot_cache[name] = info
        print(f"  [{i+1}/{len(all_target_names)}] {name} -> {info['gene'] if info else 'NOT-FOUND'}")
        time.sleep(0.35)

    report = {"clusters_go_count": {k: len(v) for k, v in cluster_gos.items()}, "drugs": {}}
    total_triples = 0
    for drug, names in drug_targets.items():
        drug_report = {"n_targets_bindingdb": len(names), "targets": []}
        for name in names:
            info = uniprot_cache.get(name)
            if not info or not info["go_ids"]:
                drug_report["targets"].append({"name": name, "gene": info["gene"] if info else None,
                                                 "matched_clusters": []})
                continue
            target_go = set(info["go_ids"])
            matched = [c for c, gos in cluster_gos.items() if target_go & gos]
            total_triples += len(matched)
            drug_report["targets"].append({
                "name": name, "gene": info["gene"], "uniprot": info["accession"],
                "go_ids": sorted(target_go), "matched_clusters": matched,
            })
        report["drugs"][drug] = drug_report

    report["total_drug_protein_pathway_triples"] = total_triples
    (DATA_REAL / "real_overlap_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nTotal real (drug, protein, pathway) triples found: {total_triples}")
    print(f"saved {DATA_REAL / 'real_overlap_report.json'}")


if __name__ == "__main__":
    main()
