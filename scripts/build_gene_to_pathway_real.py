# -*- coding: utf-8 -*-
"""Map every real gene in data_real/tier2_cell_line.csv (1,421 genes) to
DeepSADR's real 13 ENRICH() pathway clusters (data_real/deepsadr_pathway_clusters.csv),
via real UniProt GO annotations -- the SAME technique and the SAME cluster
taxonomy used for the protein side in scripts/build_real_overlap_report.py.
This consistency matters: BRIDGE(k) on the protein side and pathway node k
on the gene side must refer to the identical real pathway, or BRIDGE(.)
initializes the wrong node.

Usage:
    python scripts/build_gene_to_pathway_real.py
"""
from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

csv.field_size_limit(2**28)
GO_ID_RE = re.compile(r"GO:\d{7}")
DATA_REAL = Path("data_real")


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


def uniprot_lookup_by_gene(gene_symbol: str, tries: int = 3) -> list[str] | None:
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode({
        "query": f'gene:{gene_symbol} AND organism_id:9606 AND reviewed:true',
        "fields": "go_p",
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
                return []
            return sorted(set(GO_ID_RE.findall(json.dumps(results[0]))))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def main():
    with open(DATA_REAL / "tier2_cell_line.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
    gene_cols = [c[len("gene_"):] for c in header if c.startswith("gene_")]
    print(f"{len(gene_cols)} real genes to map")

    clusters = load_pathway_clusters(DATA_REAL / "deepsadr_pathway_clusters.csv")
    cluster_gos = cluster_go_ids(clusters)
    cluster_names = list(clusters.keys())
    print(f"{len(cluster_names)} real DeepSADR pathway clusters: {cluster_names}")

    gene_to_cluster: dict[str, list[str]] = {}
    n_matched, n_notfound = 0, 0
    for i, gene in enumerate(gene_cols):
        go_ids = uniprot_lookup_by_gene(gene)
        if go_ids is None:
            gene_to_cluster[gene] = []
            n_notfound += 1
        else:
            target_go = set(go_ids)
            matched = [c for c, gos in cluster_gos.items() if target_go & gos]
            gene_to_cluster[gene] = matched
            if matched:
                n_matched += 1
        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(gene_cols)}] matched so far: {n_matched}", flush=True)
        time.sleep(0.3)

    out = {
        "cluster_names": cluster_names,
        "gene_to_cluster": gene_to_cluster,
    }
    (DATA_REAL / "gene_to_pathway_real.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n{n_matched}/{len(gene_cols)} genes matched >=1 real pathway cluster ({n_notfound} UniProt lookup failed)")
    print(f"saved {DATA_REAL / 'gene_to_pathway_real.json'}")


if __name__ == "__main__":
    main()
