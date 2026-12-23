"""Glue between BRIDGE(.) (Tier-1 knowledge, sample-independent) and GSE
(DeepSADR's per-sample pathway-activity encoder), used by train_stage2.py
and train_stage3.py.

IMPLEMENTATION-DECISION NOTE (the proposal leaves this underspecified,
which its own Muc 9 flags as something to nail down empirically at Stage 0/1):
the de cuong writes "G_sub^k (khoi tao) = BRIDGE(k)", i.e. BRIDGE(.) sets the
*initialization* of the pathway-cluster node feature. But DeepSADR's
original Gsub^k is inherently per-sample (it comes from ENRICH() on THAT
cell-line/patient's own DEG list) -- a single global BRIDGE(k) value cannot,
by itself, let the model tell two cell lines with different pathway-k
activity apart.

Resolution used here: treat BRIDGE(k) as a sample-independent additive prior
("warm start bias" from Tier-1 binding knowledge), and keep DeepSADR's
GSE(sample_expression_at_pathway_k) as the sample-varying term:

    gene_node_feature_k = BRIDGE(k) + GSE(pathway_activity_k(sample))

This preserves (a) BRIDGE(.) actually injecting Tier-1 binding knowledge,
(b) the model's ability to tell cell lines/patients apart via their own
expression profile (DeepSADR's original mechanism), and (c) the "freeze vs
fine-tune BRIDGE(.)" ablation from Muc 4.3 (freeze/unfreeze the additive
term specifically). Re-derive this if Stage-0 experiments suggest a
different combination (e.g. gating instead of addition) works better --
that empirical choice is exactly what the ablation table in Muc 7.2 is for.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from .modules.bridge import Bridge, build_pathway_index
from .modules.brics_decompose import brics_decompose
from .modules.gene_enrich import pathway_cluster_features
from .modules.sub_extractor import GeneSubExtractor, TrainableFragmentEmbedding
from .modules.evidence_gate import EvidenceGatedBridge
from .models.tier1_model import Tier1Model


def precompute_bridge_bias(tier1_model: Tier1Model, bridge: Bridge, protein_ids: List[str],
                            protein_sequences: Dict[str, str], protein_domains: Dict[str, List[Tuple[int, int]]],
                            protein_to_pathways: Dict[str, List[int]], num_pathways: int) -> torch.Tensor:
    """Run once per training run (not per sample): BRIDGE(k) for every
    pathway cluster k, from the full Tier-1 protein/domain pool.
    """
    z_target_list, flat_ids = [], []
    for pid in protein_ids:
        domains = tier1_model.encode_protein_domains(protein_sequences[pid], protein_domains.get(pid, []))
        z_target_list.append(domains)
        flat_ids.extend([pid] * domains.size(0))
    z_target = torch.cat(z_target_list, dim=0) if z_target_list else torch.zeros(0, bridge.dim)
    pathway_index = build_pathway_index(flat_ids, protein_to_pathways, num_pathways)
    return bridge(z_target, pathway_index)  # (num_pathways, node_dim)


@torch.no_grad()
def precompute_bridge_inputs(tier1_model: Tier1Model, protein_ids: List[str],
                             protein_sequences: Dict[str, str], protein_domains: Dict[str, List[Tuple[int, int]]],
                             protein_to_pathways: Dict[str, List[int]], num_pathways: int):
    """Cache frozen Tier-1 domain rows and pathway membership.

    The bridge module itself is deliberately *not* run here.  This lets a
    trainable BRIDGE/PMA be recomputed on every Tier-2 batch instead of
    reusing a stale autograd graph.
    """
    z_target_list, flat_ids = [], []
    for pid in protein_ids:
        domains = tier1_model.encode_protein_domains(protein_sequences[pid], protein_domains.get(pid, []))
        z_target_list.append(domains.detach())
        flat_ids.extend([pid] * domains.size(0))
    z_target = torch.cat(z_target_list, dim=0) if z_target_list else torch.zeros(0, tier1_model.shared_dim)
    return z_target, build_pathway_index(flat_ids, protein_to_pathways, num_pathways)


@torch.no_grad()
def precompute_drug_conditioned_evidence(
    tier1_model: Tier1Model,
    protein_ids: List[str],
    protein_sequences: Dict[str, str],
    protein_domains: Dict[str, List[Tuple[int, int]]],
    evidence_path: str | Path,
    num_pathways: int,
    mode: str = "observed",
    seed: int = 0,
) -> Dict[str, Dict[str, torch.Tensor | str]]:
    """Build conservative ``E(drug, pathway)`` from positive target sets.

    The JSON is produced by ``audit_drug_conditioned_evidence.py``.  Target
    domain embeddings are mean pooled within each drug/pathway. Unsupported
    pairs remain exactly zero and carry coverage zero, so the gate cannot
    manufacture evidence for a missing interaction.
    """
    if mode not in {"observed", "zero", "drug_shuffle", "pathway_shuffle"}:
        raise ValueError(f"unknown drug-conditioned evidence mode: {mode}")
    raw = json.loads(Path(evidence_path).read_text(encoding="utf-8"))
    device = next(tier1_model.parameters()).device
    dim = tier1_model.shared_dim
    encoded = {
        protein_id: tier1_model.encode_protein_domains(
            protein_sequences[protein_id], protein_domains.get(protein_id, [])
        ).detach()
        for protein_id in protein_ids
    }
    observed: Dict[str, Dict[str, torch.Tensor | str]] = {}
    for item in raw.values():
        key = str(item["drug_name"]).strip().casefold()
        bias = torch.zeros(num_pathways, dim, device=device)
        coverage = torch.zeros(num_pathways, device=device)
        for pathway_text, pathway in item.get("pathways", {}).items():
            pathway_index = int(pathway_text)
            if not 0 <= pathway_index < num_pathways:
                continue
            rows = []
            weights = []
            for target in pathway.get("proteins", []):
                target_rows = encoded.get(str(target["protein_id"]))
                if target_rows is None or target_rows.numel() == 0:
                    continue
                rows.append(target_rows)
                weights.extend([float(target.get("similarity", 1.0))] * target_rows.size(0))
            if rows:
                values = torch.cat(rows, dim=0)
                weight = torch.tensor(weights, dtype=values.dtype, device=device).unsqueeze(-1)
                bias[pathway_index] = (values * weight).sum(dim=0) / weight.sum().clamp_min(1e-8)
                coverage[pathway_index] = 1.0
        observed[key] = {
            "bias": bias, "coverage": coverage, "source_drug": key,
            "target_supported": bool(float(coverage.sum()) > 0),
        }

    names = sorted(observed)
    if mode == "zero":
        for name in names:
            observed[name] = {
                "bias": torch.zeros_like(observed[name]["bias"]),
                "coverage": torch.zeros_like(observed[name]["coverage"]),
                "source_drug": name,
                "target_supported": observed[name]["target_supported"],
            }
    elif mode == "drug_shuffle" and len(names) > 1:
        # A deterministic cyclic permutation guarantees no drug keeps its own
        # evidence, unlike a random permutation with possible fixed points.
        offset = 1 + int(seed) % (len(names) - 1)
        sources = names[offset:] + names[:offset]
        original = observed
        observed = {
            target: {
                "bias": original[source]["bias"].clone(),
                "coverage": original[source]["coverage"].clone(),
                "source_drug": source,
                "target_supported": original[target]["target_supported"],
            }
            for target, source in zip(names, sources)
        }
    elif mode == "pathway_shuffle":
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        permutation = torch.randperm(num_pathways, generator=generator).to(device)
        for name in names:
            observed[name] = {
                "bias": observed[name]["bias"][permutation].clone(),
                "coverage": observed[name]["coverage"][permutation].clone(),
                "source_drug": name,
                "target_supported": observed[name]["target_supported"],
            }
    return observed


def load_pretrained_drug_conditioned_evidence(
    evidence_path: str | Path,
    num_pathways: int,
    node_dim: int,
    device: torch.device | str,
    mode: str = "observed",
    seed: int = 0,
) -> Dict[str, Dict[str, torch.Tensor | str]]:
    """Load a frozen pair-evidence artifact and apply matched semantic controls."""
    if mode not in {"observed", "zero", "drug_shuffle", "pathway_shuffle"}:
        raise ValueError(f"unknown drug-conditioned evidence mode: {mode}")
    payload = torch.load(evidence_path, map_location="cpu", weights_only=False)
    if payload.get("format") != "pretrained_pair_evidence_v1":
        raise ValueError(f"unsupported pretrained evidence format in {evidence_path}")
    if int(payload["num_pathways"]) != int(num_pathways) or int(payload["latent_dim"]) != int(node_dim):
        raise ValueError("pretrained evidence shape does not match Stage-2 pathway/node dimensions")
    observed = {}
    for name, item in payload["evidence"].items():
        entry = {
            "bias": item["bias"].to(device),
            "coverage": item["coverage"].to(device),
            "source_drug": str(item.get("source_drug", name)),
            "target_supported": bool(item.get("target_supported", False)),
        }
        if "provenance_weight" in item:
            entry["provenance_weight"] = item["provenance_weight"].to(device)
        if "n_targets" in item:
            entry["n_targets"] = item["n_targets"].to(device)
        observed[name] = entry
    names = sorted(observed)
    if mode == "zero":
        for name in names:
            observed[name]["bias"] = torch.zeros_like(observed[name]["bias"])
            observed[name]["coverage"] = torch.zeros_like(observed[name]["coverage"])
    elif mode == "drug_shuffle" and len(names) > 1:
        offset = 1 + int(seed) % (len(names) - 1)
        sources = names[offset:] + names[:offset]
        original = observed
        rebuilt = {}
        for target, source in zip(names, sources):
            entry = {
                "bias": original[source]["bias"].clone(),
                "coverage": original[source]["coverage"].clone(),
                "source_drug": source,
                "target_supported": original[target]["target_supported"],
            }
            if "provenance_weight" in original[source]:
                entry["provenance_weight"] = original[source]["provenance_weight"].clone()
            if "n_targets" in original[source]:
                entry["n_targets"] = original[source]["n_targets"].clone()
            rebuilt[target] = entry
        observed = rebuilt
    elif mode == "pathway_shuffle":
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        permutation = torch.randperm(num_pathways, generator=generator).to(device)
        for name in names:
            observed[name]["bias"] = observed[name]["bias"][permutation].clone()
            observed[name]["coverage"] = observed[name]["coverage"][permutation].clone()
            if "provenance_weight" in observed[name]:
                observed[name]["provenance_weight"] = observed[name]["provenance_weight"][permutation].clone()
            if "n_targets" in observed[name]:
                observed[name]["n_targets"] = observed[name]["n_targets"][permutation].clone()
    return observed


def load_lincs_evidence(
    evidence_path: str | Path,
    num_pathways: int,
    device: torch.device | str,
    mode: str = "observed",
) -> Dict[str, Dict[str, torch.Tensor | str]]:
    """Load LINCS L1000 drug-conditioned evidence (an independent, scalar-per-
    pathway transcriptional-perturbation signal, separate from and structurally
    different to the dense BindingDB pair-evidence embedding)."""
    if mode not in {"observed", "zero"}:
        raise ValueError(f"unknown LINCS evidence mode: {mode}")
    payload = torch.load(evidence_path, map_location="cpu", weights_only=False)
    if payload.get("format") != "lincs_l1000_evidence_v1":
        raise ValueError(f"unsupported LINCS evidence format in {evidence_path}")
    if int(payload["num_pathways"]) != int(num_pathways):
        raise ValueError("LINCS evidence pathway count does not match Stage-2 config")
    observed = {}
    for name, item in payload["evidence"].items():
        bias = item["bias"].to(device)
        coverage = item["coverage"].to(device)
        if mode == "zero":
            bias = torch.zeros_like(bias)
            coverage = torch.zeros_like(coverage)
        observed[name] = {
            "bias": bias,
            "coverage": coverage,
            "source_drug": str(item.get("source_drug", name)),
            "target_supported": bool(item.get("target_supported", False)),
            "n_signatures_used": int(item.get("n_signatures_used", 0)),
        }
    return observed


def select_drug_conditioned_evidence(
    evidence: Dict[str, Dict[str, torch.Tensor | str]],
    drug_name: str,
    fallback: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, str, bool]:
    """Look up evidence by normalized response-drug name with a zero fallback."""
    key = str(drug_name or "").strip().casefold()
    item = evidence.get(key)
    if item is None:
        return torch.zeros_like(fallback), fallback.new_zeros(fallback.size(0)), "", False
    return (item["bias"], item["coverage"], str(item["source_drug"]),
            bool(item.get("target_supported", float(item["coverage"].sum()) > 0)))


def make_drug_node_features(tier1_model: Tier1Model | None, smiles: str, node_dim: int,
                             variant: str = "bridge_attention",
                             device: torch.device | str = "cpu",
                             fragment_embedder: TrainableFragmentEmbedding | None = None) -> torch.Tensor:
    if variant == "evidence_gated_matched" and fragment_embedder is not None:
        return fragment_embedder(brics_decompose(smiles) or [smiles])
    if variant == "from_scratch" or tier1_model is None:
        frags = brics_decompose(smiles) or [smiles]
        if fragment_embedder is not None:
            return fragment_embedder(frags)  # real trainable "learn from scratch" features
        # No embedder supplied (e.g. a caller that only needs shapes) -- zeros
        # would silently make every drug indistinguishable, so this is a
        # deliberate footgun-avoidance: fail loudly instead of training on
        # meaningless constant features.
        raise ValueError(
            "variant='from_scratch' requires a fragment_embedder (TrainableFragmentEmbedding) -- "
            "constant zero features would make the model unable to tell drugs apart."
        )
    if variant == "bridge_random":
        n_frags = max(1, len(brics_decompose(smiles)))
        return torch.randn(n_frags, node_dim, device=device)
    return tier1_model.encode_drug_fragments(smiles)  # device follows tier1_model's own device


def make_gene_node_features(bridge_bias: torch.Tensor, gse: GeneSubExtractor, gene_expr: Dict[str, float],
                            pathway_to_genes: Dict[str, List[str]], variant: str = "bridge_attention",
                             freeze_bridge_bias: bool = True,
                             drug_feats: torch.Tensor | None = None,
                             evidence_gate: EvidenceGatedBridge | None = None,
                             evidence_coverage: torch.Tensor | None = None,
                             return_gate: bool = False):
    """bridge_bias: (num_pathways, node_dim) from precompute_bridge_bias(), or
    zeros(num_pathways, node_dim) for the "from_scratch"/"bridge_random"
    ablation variants (in which case this reduces to plain GSE, i.e. DeepSADR).
    """
    import numpy as np

    device = next(gse.parameters()).device
    cluster_feats = pathway_cluster_features(gene_expr, pathway_to_genes)  # (num_pathways,)
    cluster_feats_t = torch.tensor(cluster_feats, dtype=torch.float32, device=device).unsqueeze(-1)  # (num_pathways, 1)
    sample_term = gse(cluster_feats_t)  # (num_pathways, node_dim)

    bias = bridge_bias.detach() if freeze_bridge_bias else bridge_bias
    if variant == "from_scratch":
        bias = torch.zeros_like(sample_term)
    if evidence_gate is not None and variant in ("evidence_gated", "evidence_gated_matched"):
        coverage = evidence_coverage if evidence_coverage is not None else (bridge_bias.abs().sum(dim=-1) > 1e-8).float()
        gated, alpha = evidence_gate(sample_term, bias, drug_feats if drug_feats is not None else sample_term, coverage)
        return (gated, alpha) if return_gate else gated
    out = bias + sample_term
    return (out, None) if return_gate else out
