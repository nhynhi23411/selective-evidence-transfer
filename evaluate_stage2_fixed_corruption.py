"""Evaluate one trained Stage-2 reliability checkpoint under inference-only evidence corruption."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from b2bnet.data.tier2_dataset import CellLineDataset
from b2bnet.eval.metrics import auc_aupr
from b2bnet.models.tier2_model import DeepSADRCore
from b2bnet.modules.brics_decompose import brics_decompose
from b2bnet.modules.evidence_gate import EvidenceGatedBridge
from b2bnet.modules.evidence_reliability import EvidenceReliabilityEstimator
from b2bnet.modules.gene_enrich import pathway_cluster_features
from b2bnet.modules.sub_extractor import GeneSubExtractor, TrainableFragmentEmbedding
from b2bnet.pipeline_utils import select_drug_conditioned_evidence


SEVERITIES = (0.25, 0.50, 0.75, 1.00)


def clone_evidence(evidence, device):
    out = {}
    for name, item in evidence.items():
        entry = {
            "bias": item["bias"].to(device).clone(),
            "coverage": item["coverage"].to(device).clone(),
            "source_drug": item.get("source_drug", name),
            "target_supported": bool(item.get("target_supported", False)),
        }
        if "provenance_weight" in item:
            entry["provenance_weight"] = item["provenance_weight"].to(device).clone()
        if "n_targets" in item:
            entry["n_targets"] = item["n_targets"].to(device).clone()
        out[name] = entry
    return out


def corrupt(observed, mode: str, severity: float, seed: int):
    result = clone_evidence(observed, next(iter(observed.values()))["bias"].device)
    names = sorted(result)
    if mode == "zero":
        for item in result.values():
            item["bias"].zero_(); item["coverage"].zero_()
            if "provenance_weight" in item:
                item["provenance_weight"].zero_()
            if "n_targets" in item:
                item["n_targets"].zero_()
        return result
    if mode == "drug_shuffle":
        offset = 1 + seed % (len(names) - 1)
        sources = names[offset:] + names[:offset]
        original = clone_evidence(result, next(iter(result.values()))["bias"].device)
        for target, source in zip(names, sources):
            result[target]["bias"] = original[source]["bias"].clone()
            result[target]["coverage"] = original[source]["coverage"].clone()
            result[target]["source_drug"] = source
            if "provenance_weight" in original[source]:
                result[target]["provenance_weight"] = original[source]["provenance_weight"].clone()
            if "n_targets" in original[source]:
                result[target]["n_targets"] = original[source]["n_targets"].clone()
        return result
    for position, name in enumerate(names):
        item = result[name]
        available = torch.where(item["coverage"] > 0)[0]
        if not len(available):
            continue
        stable = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
        generator = torch.Generator(device="cpu").manual_seed(seed + stable + position)
        if mode == "removal":
            count = min(len(available), int(np.ceil(severity * len(available))))
            chosen = available[torch.randperm(len(available), generator=generator)[:count].to(available.device)]
            item["bias"][chosen] = 0
            item["coverage"][chosen] = 0
            # A pathway that gets removed loses its supporting-target
            # provenance too -- it is no longer "covered" by any evidence,
            # weak or strong, so provenance_weight/n_targets must go with it.
            if "provenance_weight" in item:
                item["provenance_weight"][chosen] = 0
            if "n_targets" in item:
                item["n_targets"][chosen] = 0
        elif mode == "pathway_shuffle":
            count = min(len(available), max(2, int(np.ceil(severity * len(available)))))
            chosen = available[torch.randperm(len(available), generator=generator)[:count].to(available.device)]
            # A cyclic shift guarantees a non-identity control even when only
            # two pathways are selected; random permutations can silently keep
            # every pathway fixed and invalidate low-severity comparisons.
            source = torch.roll(chosen, shifts=1)
            item["bias"][chosen] = item["bias"][source].clone()
            item["coverage"][chosen] = item["coverage"][source].clone()
            if "provenance_weight" in item:
                item["provenance_weight"][chosen] = item["provenance_weight"][source].clone()
            if "n_targets" in item:
                item["n_targets"][chosen] = item["n_targets"][source].clone()
        elif mode == "noise":
            values = item["bias"][available]
            mean, std = values.mean(), values.std(unbiased=False).clamp_min(1e-6)
            noise = torch.randn(values.shape, generator=generator, dtype=values.dtype).to(values.device)
            noise = noise * std + mean
            item["bias"][available] = (1.0 - severity) * values + severity * noise
        else:
            raise ValueError(mode)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260822)
    args = parser.parse_args()
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if ckpt.get("evidence_gate_state") is None or ckpt.get("drug_conditioned_evidence") is None:
        raise ValueError("fixed corruption requires a drug-conditioned gated checkpoint")

    core = DeepSADRCore(
        node_dim=cfg["node_dim"], hidden_dim=cfg["hidden_dim"], latent_dim=cfg["latent_dim"],
        threshold=cfg["threshold"], ar_encoder_layers=cfg["ar_encoder_layers"],
        ar_decoder_sabs=cfg["ar_decoder_sabs"], dropout=cfg["dropout"],
        readout_mode=cfg.get("readout_mode", "adaptive"),
    ).to(device)
    core.load_state_dict(ckpt["core_state"]); core.eval()
    gse = GeneSubExtractor(in_dim=1, dim=cfg["node_dim"]).to(device)
    gse.load_state_dict(ckpt["gse_state"]); gse.eval()
    fragment = TrainableFragmentEmbedding(cfg["node_dim"]).to(device)
    fragment.load_state_dict(ckpt["fragment_embedder_state"]); fragment.eval()
    gate = EvidenceGatedBridge(
        cfg["node_dim"], hidden=cfg.get("gate_hidden_dim", 128), dropout=cfg["dropout"],
        safe_residual=cfg.get("safe_residual", False),
        transfer_scale_init=cfg.get("transfer_scale_init", 1.0),
        density_normalization=cfg.get("evidence_density_normalization", "none"),
    ).to(device)
    gate.load_state_dict(ckpt["evidence_gate_state"]); gate.eval()
    reliability_estimator = None
    if ckpt.get("reliability_estimator_state") is not None:
        reliability_estimator = EvidenceReliabilityEstimator(
            cfg["node_dim"], cfg["node_init"]["num_pathways"],
            hidden=cfg.get("reliability_hidden_dim", 32), dropout=cfg["dropout"],
        ).to(device)
        reliability_estimator.load_state_dict(ckpt["reliability_estimator_state"])
        reliability_estimator.eval()

    observed = clone_evidence(ckpt["drug_conditioned_evidence"], device)
    conditions = {"observed": observed, "zero": corrupt(observed, "zero", 1, args.seed),
                  "drug_shuffle": corrupt(observed, "drug_shuffle", 1, args.seed)}
    for severity in SEVERITIES:
        suffix = f"{int(severity * 100):03d}"
        for mode in ("removal", "pathway_shuffle", "noise"):
            conditions[f"{mode}_{suffix}"] = corrupt(observed, mode, severity, args.seed)

    dataset = CellLineDataset(cfg["data"]["csv_path"], max_rows=cfg["data"].get("max_rows"))
    test_indices = ckpt["tier2_eval"]["test_indices"]
    threshold = ckpt["tier2_eval"].get("density_abstention_threshold")
    pathway_to_genes = ckpt["pathway_to_genes"]

    provenance_cap = ckpt["tier2_eval"].get("provenance_cap")
    use_provenance = cfg.get("evidence_confidence_mode") == "provenance_n_targets"
    if use_provenance and provenance_cap is None:
        # Older checkpoints (trained before provenance_cap was persisted)
        # recompute it here from the same saved training indices and
        # drug_conditioned_evidence, matching train_stage2.py's logic
        # exactly so results are reproducible from the checkpoint alone.
        train_indices = ckpt["tier2_eval"]["train_indices"]
        train_drug_names = {
            (dataset.examples[i].drug_name or dataset.examples[i].drug_smiles).strip().casefold()
            for i in train_indices
        }
        train_n_targets = [
            float(v) for name, item in ckpt["drug_conditioned_evidence"].items()
            if name in train_drug_names and bool(item.get("target_supported", False))
            and "n_targets" in item
            for v in item["n_targets"][item["coverage"] > 0].tolist()
        ]
        provenance_cap = max(1.0, float(torch.tensor(train_n_targets).quantile(0.75).item()))
        print(f"[fixed-corruption] recomputed provenance_cap={provenance_cap:.2f} "
              f"from {len(train_n_targets)} training pathway-observations", flush=True)
    fallback_bias = ckpt["bridge_bias"].to(device)
    raw = np.stack([pathway_cluster_features(ex.gene_expr, pathway_to_genes) for ex in dataset.examples])
    raw = torch.tensor(raw, dtype=torch.float32, device=device).unsqueeze(-1)
    fragment_cache = {s: (brics_decompose(s) or [s]) for s in {ex.drug_smiles for ex in dataset.examples}}
    with torch.no_grad():
        drug_cache = {s: fragment(fragment_cache[s]) for s in fragment_cache}

    output = {"checkpoint": args.checkpoint, "threshold": threshold, "conditions": {}}
    batch_size = int(cfg["train"]["batch_size"])
    for condition, evidence in conditions.items():
        predictions, labels, names, supports, alphas = [], [], [], [], []
        with torch.no_grad():
            for start in range(0, len(test_indices), batch_size):
                indices = test_indices[start:start + batch_size]
                sample_terms = gse(raw[indices])
                drugs, genes = [], []
                for local, index in enumerate(indices):
                    ex = dataset[index]
                    d = drug_cache[ex.drug_smiles]
                    bias, coverage, _, supported = select_drug_conditioned_evidence(
                        evidence, ex.drug_name, fallback_bias,
                    )
                    if threshold is not None and float(coverage.sum()) > float(threshold):
                        bias, coverage = torch.zeros_like(bias), torch.zeros_like(coverage)
                    elif use_provenance:
                        drug_item = evidence.get(str(ex.drug_name or "").strip().casefold())
                        if drug_item is not None and "n_targets" in drug_item:
                            confidence = (drug_item["n_targets"] / provenance_cap).clamp(max=1.0)
                            coverage = confidence * (coverage > 0).to(confidence)
                    reliability = (reliability_estimator(bias, coverage)[1]
                                   if reliability_estimator is not None else None)
                    gene, alpha = gate(sample_terms[local], bias, d, coverage, reliability=reliability)
                    drugs.append(d); genes.append(gene); labels.append(ex.response)
                    names.append(ex.drug_name or ex.drug_smiles); supports.append(supported)
                    alphas.append(float(alpha.mean()))
                logits, _, _ = core.forward_batch(drugs, genes)
                predictions.extend(torch.sigmoid(logits).cpu().tolist())
        per_drug = {}
        for drug in sorted(set(names)):
            ids = [i for i, value in enumerate(names) if value == drug]
            metric = auc_aupr([labels[i] for i in ids], [predictions[i] for i in ids])
            metric.update({"n": len(ids), "evidence_supported": bool(supports[ids[0]]),
                           "mean_alpha": float(np.mean([alphas[i] for i in ids]))})
            per_drug[drug] = metric
        supported_auc = [v["auc"] for v in per_drug.values() if v["evidence_supported"] and np.isfinite(v["auc"])]
        output["conditions"][condition] = {
            "macro_auc": float(np.mean([v["auc"] for v in per_drug.values() if np.isfinite(v["auc"])])),
            "supported_macro_auc": float(np.mean(supported_auc)),
            "per_drug": per_drug, "predictions": predictions, "labels": labels,
        }
        print(f"[fixed-corruption] {condition}: supported={np.mean(supported_auc):.4f}", flush=True)
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
