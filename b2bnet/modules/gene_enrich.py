"""Genomic profile -> pathway-cluster decomposition, DeepSADR Eq. 2 (ENRICH),
using gseapy (Fang et al., 2022) as the proposal specifies (Muc 4.3: "dùng
chính công cụ gseapy mà DeepSADR đã dùng cho bước ENRICH").

Two code paths:

  - `enrich_pathways_gseapy(gene_list, gene_sets, ...)`: real gene set
    enrichment via gseapy against a KEGG/GO library. `gene_sets` can be a
    library name for gseapy.enrich's online Enrichr backend (needs internet)
    or a local .gmt file path (fully offline once you have the .gmt).
    This is what should be used for the real DepMap/TCGA/BindingDB run, and
    is also what Muc 6.2's Stage-0 protein->pathway overlap analysis calls.

  - `cluster_genes_offline(expr_matrix, gene_ids, num_clusters)`: a
    dependency-light KMeans fallback over gene expression profiles, used
    only when no real gene-set library is available (e.g. in this repo's
    synthetic-data smoke test). It has no biological grounding -- it is a
    shape/plumbing stand-in only, exactly like encoders.HashProjectionEncoder.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

try:
    import gseapy as gp

    _HAS_GSEAPY = True
except ImportError:  # pragma: no cover
    _HAS_GSEAPY = False


def enrich_pathways_gseapy(gene_list: List[str], gene_sets: str, organism: str = "human",
                            outdir: Optional[str] = None) -> Dict[str, List[str]]:
    """Run over-representation analysis on `gene_list` (e.g. cancer DEGs).

    Returns {pathway_term: [member_genes_from_gene_list]} for terms passing
    gseapy's default significance filtering. `gene_sets` is either an
    Enrichr library name (e.g. "KEGG_2021_Human", "GO_Biological_Process_2021")
    or a path to a local .gmt file.
    """
    if not _HAS_GSEAPY:
        raise ImportError("gseapy is required for real ENRICH() -- pip install gseapy")

    enr = gp.enrich(gene_list=gene_list, gene_sets=gene_sets, outdir=outdir) if gene_sets.endswith(".gmt") else \
        gp.enrichr(gene_list=gene_list, gene_sets=[gene_sets], organism=organism, outdir=outdir)

    result: Dict[str, List[str]] = {}
    df = enr.results
    sig = df[df["Adjusted P-value"] < 0.05] if "Adjusted P-value" in df.columns else df
    for _, row in sig.iterrows():
        term = row["Term"]
        genes = row["Genes"].split(";") if isinstance(row.get("Genes"), str) else []
        result[term] = [g for g in genes if g in gene_list]
    return result


def pathway_cluster_features(expr: Dict[str, float], pathway_to_genes: Dict[str, List[str]]) -> np.ndarray:
    """Aggregate a sample's gene expression into one scalar per pathway
    cluster (mean expression of member genes present in the profile),
    producing the raw input to GSE (modules/sub_extractor.GeneSubExtractor).
    """
    feats = np.zeros(len(pathway_to_genes), dtype=np.float32)
    for k, (_, genes) in enumerate(pathway_to_genes.items()):
        vals = [expr[g] for g in genes if g in expr]
        feats[k] = float(np.mean(vals)) if vals else 0.0
    return feats


def cluster_genes_offline(expr_matrix: np.ndarray, gene_ids: List[str], num_clusters: int,
                           seed: int = 0) -> Dict[str, List[str]]:
    """Fallback offline substitute for enrich_pathways_gseapy, used only when
    no real KEGG/GO gene-set library is available. Clusters genes by
    correlation of their expression profile across samples (rows=samples,
    cols=genes) via KMeans -- a purely statistical grouping, NOT a real
    biological pathway assignment. Use only for smoke-testing the pipeline.
    """
    from sklearn.cluster import KMeans

    X = expr_matrix.T  # (num_genes, num_samples)
    if X.shape[0] < num_clusters:
        num_clusters = max(1, X.shape[0])
    km = KMeans(n_clusters=num_clusters, n_init=10, random_state=seed).fit(X)
    clusters: Dict[str, List[str]] = {f"pseudo_pathway_{k}": [] for k in range(num_clusters)}
    for gene, label in zip(gene_ids, km.labels_):
        clusters[f"pseudo_pathway_{label}"].append(gene)
    return clusters
