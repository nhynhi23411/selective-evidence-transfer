"""Materialize frozen drug--pathway evidence from a pretrained pair encoder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from b2bnet.modules.pretrained_pair_encoder import PretrainedPairEncoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="checkpoints/pretrained_embedding_cache/embeddings.pt")
    parser.add_argument("--checkpoint", default="checkpoints/pretrained_pair_encoder/pair_encoder.pt")
    parser.add_argument("--audit", default="checkpoints/drug_conditioned_evidence_audit/drug_conditioned_positive_evidence.json")
    parser.add_argument("--output", default="checkpoints/pretrained_pair_evidence/evidence.pt")
    parser.add_argument("--num_pathways", type=int, default=13)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = PretrainedPairEncoder(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    drug_index = {str(key): index for index, key in enumerate(cache["drug_keys"])}
    protein_index = {str(key): index for index, key in enumerate(cache["protein_keys"])}
    drug_embeddings = cache["drug_embeddings"].float()
    protein_embeddings = cache["protein_embeddings"].float()
    raw = json.loads(Path(args.audit).read_text(encoding="utf-8"))
    evidence = {}
    missing_drugs, missing_proteins = [], set()

    with torch.no_grad():
        for canonical_smiles, item in raw.items():
            name = str(item["drug_name"]).strip().casefold()
            bias = torch.zeros(args.num_pathways, model.latent_dim)
            coverage = torch.zeros(args.num_pathways)
            provenance_weight = torch.zeros(args.num_pathways)
            n_targets = torch.zeros(args.num_pathways)
            drug_id = drug_index.get(canonical_smiles)
            if drug_id is None:
                missing_drugs.append(name)
            else:
                drug = drug_embeddings[drug_id].to(device).unsqueeze(0)
                for pathway_text, pathway in item.get("pathways", {}).items():
                    pathway_index = int(pathway_text)
                    if not 0 <= pathway_index < args.num_pathways:
                        continue
                    latents, weights = [], []
                    for target in pathway.get("proteins", []):
                        protein_id = str(target["protein_id"])
                        protein_id_index = protein_index.get(protein_id)
                        if protein_id_index is None:
                            missing_proteins.add(protein_id)
                            continue
                        protein = protein_embeddings[protein_id_index].to(device).unsqueeze(0)
                        latent = model.encode_pair(drug, protein, mode="pair").squeeze(0).cpu()
                        weight = float(target.get("similarity", 1.0)) * float(target.get("observations", 1.0))
                        latents.append(latent)
                        weights.append(weight)
                    if latents:
                        values = torch.stack(latents)
                        weight_tensor = torch.tensor(weights, dtype=values.dtype).unsqueeze(-1)
                        bias[pathway_index] = (values * weight_tensor).sum(0) / weight_tensor.sum().clamp_min(1e-8)
                        coverage[pathway_index] = 1.0
                        # Preserve the provenance strength that the weighted
                        # mean above otherwise discards: how many independent
                        # BindingDB target matches, weighted by similarity and
                        # observation count, support this pathway entry. A
                        # pathway backed by one weak match and one backed by
                        # ten strong matches currently look identical
                        # (coverage=1.0 either way); this is the real signal
                        # a binary coverage flag cannot represent.
                        provenance_weight[pathway_index] = float(weight_tensor.sum().item())
                        n_targets[pathway_index] = float(len(latents))
            evidence[name] = {
                "bias": bias,
                "coverage": coverage,
                "provenance_weight": provenance_weight,
                "n_targets": n_targets,
                "source_drug": name,
                "target_supported": bool(coverage.sum() > 0),
            }

    payload = {
        "format": "pretrained_pair_evidence_v1",
        "num_pathways": args.num_pathways,
        "latent_dim": model.latent_dim,
        "pair_checkpoint": str(args.checkpoint),
        "embedding_cache": str(args.cache),
        "audit_source": str(args.audit),
        "split_manifest": checkpoint.get("split_manifest"),
        "evidence": evidence,
        "diagnostics": {
            "drugs": len(evidence),
            "supported_drugs": sum(bool(value["target_supported"]) for value in evidence.values()),
            "missing_drugs": sorted(missing_drugs),
            "missing_proteins": sorted(missing_proteins),
            "finite": all(torch.isfinite(value["bias"]).all().item() for value in evidence.values()),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    output.with_suffix(".json").write_text(json.dumps({
        key: value for key, value in payload.items() if key != "evidence"
    }, indent=2), encoding="utf-8")
    print(json.dumps(payload["diagnostics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
