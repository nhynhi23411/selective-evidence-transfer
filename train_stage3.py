"""Stage 3 training: Tier-3 patient fine-tuning + multi-seed evaluation with
the statistical-significance plan added to de cuong Muc 7.3 (>= 10 seeds,
bootstrap CI, paired Wilcoxon vs a DeepSADR-goc score list if supplied).

Usage:
    python train_stage3.py --config configs/tier3.yaml
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml

from b2bnet.data.tier3_dataset import PatientDataset, make_synthetic_tier3
from b2bnet.eval.metrics import auc_aupr
from b2bnet.eval.significance import compare_methods, format_result
from b2bnet.models.tier1_model import MODALITIES, Tier1Model
from b2bnet.models.tier2_model import DeepSADRCore
from b2bnet.models.tier3_model import PatientFineTuneModel, tier3_loss
from b2bnet.modules.encoders import build_encoder
from b2bnet.modules.sub_extractor import GeneSubExtractor, TrainableFragmentEmbedding
from b2bnet.modules.evidence_gate import EvidenceGatedBridge
from b2bnet.pipeline_utils import (
    make_drug_node_features, make_gene_node_features, select_drug_conditioned_evidence,
)


def load_tier1_model(checkpoint_path: str, device: torch.device) -> Tier1Model:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg1 = ckpt["config"]
    if cfg1["encoder_kind"] == "hf":
        encoders = {m: build_encoder("hf", model_name=cfg1["encoders_hf"][m]) for m in MODALITIES}
    else:
        encoders = {m: build_encoder("hash", out_dim=64) for m in MODALITIES}
    model = Tier1Model(encoders, shared_dim=cfg1["shared_dim"], use_modality_dropout=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model.to(device)


def load_tier2(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if ckpt.get("isolated_residual_state") is not None:
        raise NotImplementedError(
            "Tier-3 loading for isolated-residual checkpoints is intentionally "
            "disabled until the Tier-2 scaffold decision gate passes; silently "
            "dropping the logit residual would invalidate the protocol."
        )
    cfg2 = ckpt["config"]
    core = DeepSADRCore(
        node_dim=cfg2["node_dim"], hidden_dim=cfg2["hidden_dim"], latent_dim=cfg2["latent_dim"],
        threshold=cfg2["threshold"], ar_encoder_layers=cfg2["ar_encoder_layers"],
        ar_decoder_sabs=cfg2["ar_decoder_sabs"], dropout=cfg2["dropout"],
        readout_mode=cfg2.get("readout_mode", "adaptive"),
    )
    core.load_state_dict(ckpt["core_state"])
    core = core.to(device)
    core.eval()
    gse = GeneSubExtractor(in_dim=1, dim=cfg2["node_dim"])
    gse.load_state_dict(ckpt["gse_state"])
    gse = gse.to(device)
    # Patient features are frozen Tier-2 representations.  Leaving GSE in
    # train mode would apply a new dropout mask while featurizing every
    # patient and make evaluation depend on incidental RNG consumption.
    gse.eval()
    for p in gse.parameters():
        p.requires_grad = False
    bridge_bias = ckpt["bridge_bias"].to(device)

    fragment_embedder = None
    if ckpt.get("fragment_embedder_state") is not None:
        fragment_embedder = TrainableFragmentEmbedding(cfg2["node_dim"]).to(device)
        fragment_embedder.load_state_dict(ckpt["fragment_embedder_state"])
        for p in fragment_embedder.parameters():
            p.requires_grad = False
        fragment_embedder.eval()

    evidence_gate = None
    if ckpt.get("evidence_gate_state") is not None:
        evidence_gate = EvidenceGatedBridge(
            cfg2["node_dim"], hidden=cfg2.get("gate_hidden_dim", 128), dropout=cfg2["dropout"],
            safe_residual=cfg2.get("safe_residual", False),
            transfer_scale_init=cfg2.get("transfer_scale_init", 1.0),
        ).to(device)
        evidence_gate.load_state_dict(ckpt["evidence_gate_state"])
        evidence_gate.eval()
        for p in evidence_gate.parameters():
            p.requires_grad = False
    evidence_coverage = ckpt.get("evidence_coverage")
    if evidence_coverage is not None:
        evidence_coverage = evidence_coverage.to(device)
    conditioned_evidence = ckpt.get("drug_conditioned_evidence")
    if conditioned_evidence is not None:
        conditioned_evidence = {
            name: {
                "bias": item["bias"].to(device),
                "coverage": item["coverage"].to(device),
                "source_drug": item.get("source_drug", name),
                "target_supported": item.get("target_supported", False),
            }
            for name, item in conditioned_evidence.items()
        }
    return (core, gse, bridge_bias, ckpt["pathway_to_genes"], cfg2,
            fragment_embedder, evidence_gate, evidence_coverage, conditioned_evidence)


def run_one_seed(cfg, core_template, gse, bridge_bias, pathway_to_genes, node_dim, variant, seed: int,
                  tier1_model: Tier1Model | None, device: torch.device,
                  fragment_embedder: TrainableFragmentEmbedding | None = None,
                  evidence_gate: EvidenceGatedBridge | None = None,
                  evidence_coverage: torch.Tensor | None = None,
                  conditioned_evidence: dict | None = None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)

    if cfg["data"]["csv_path"]:
        dataset = PatientDataset(csv_path=cfg["data"]["csv_path"], max_rows=cfg["data"].get("max_rows"))
    else:
        dataset = make_synthetic_tier3(
            n=cfg["data"]["synthetic_n"], num_genes=cfg["data"]["synthetic_num_genes"], seed=seed
        )
    train_ds, test_ds = dataset.split_train_test(
        train_frac=cfg["train"]["train_frac"], seed=seed,
        stratify_by_drug=cfg["train"].get("stratify_by_drug", True),
        protocol=cfg["train"].get("split_protocol", "random"),
        held_out_drug=cfg["train"].get("held_out_drug"),
        held_out_cancer=cfg["train"].get("held_out_cancer"),
    )

    ft_model = PatientFineTuneModel(
        core_template, ar_encoder_layers=cfg["ar_encoder_layers"], ar_decoder_sabs=cfg["ar_decoder_sabs"],
        dropout=cfg["dropout"],
    ).to(device)
    opt = torch.optim.AdamW(
        [p for p in ft_model.parameters() if p.requires_grad], lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    def featurize(examples):
        # Drug/gene node features MUST be built the same way Tier 2 built
        # them (same variant, same Tier-1 model) -- the frozen SGAE/interaction
        # module was trained on that feature distribution; feeding it
        # differently-sourced features at Tier-3 time would be silently wrong.
        d_list, g_list, y_list, gate_list = [], [], [], []
        supported_list, source_list = [], []
        with torch.no_grad():
            for ex in examples:
                d = make_drug_node_features(tier1_model, ex.drug_smiles, node_dim, variant=variant, device=device,
                                             fragment_embedder=fragment_embedder)
                sample_bias = bridge_bias
                sample_coverage = evidence_coverage
                source_drug = ""
                target_supported = False
                if conditioned_evidence is not None:
                    sample_bias, sample_coverage, source_drug, target_supported = select_drug_conditioned_evidence(
                        conditioned_evidence, ex.drug_name, bridge_bias
                    )
                g, alpha = make_gene_node_features(
                    sample_bias, gse, ex.gene_expr, pathway_to_genes, variant=variant,
                    freeze_bridge_bias=True, drug_feats=d, evidence_gate=evidence_gate,
                    evidence_coverage=sample_coverage, return_gate=True,
                )
                d_list.append(d)
                g_list.append(g)
                y_list.append(ex.response)
                gate_list.append(alpha.detach().cpu().tolist() if alpha is not None else None)
                supported_list.append(target_supported)
                has_injected_evidence = bool(
                    sample_coverage is not None and float(sample_coverage.sum()) > 0
                )
                source_list.append(source_drug if has_injected_evidence else "")
        return (
            d_list,
            g_list,
            torch.tensor(y_list, dtype=torch.float32, device=device),
            [ex.drug_name or ex.drug_smiles for ex in examples],
            [ex.patient_id for ex in examples],
            gate_list,
            supported_list,
            source_list,
        )

    (train_d, train_g, train_y, train_drugs, train_patient_ids, train_gates,
     train_supported, train_sources) = featurize(train_ds.examples)
    (test_d, test_g, test_y, test_drugs, test_patient_ids, test_gates,
     test_supported, test_sources) = featurize(test_ds.examples)

    batch_size = cfg["train"]["batch_size"]
    for epoch in range(cfg["train"]["epochs"]):
        perm = torch.randperm(len(train_d)).tolist()
        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = ft_model.forward_batch([train_d[i] for i in idx], [train_g[i] for i in idx])
            loss = tier3_loss(pred, train_y[idx], response_loss=cfg["train"].get("response_loss", "mse"))
            loss.backward()
            opt.step()

    ft_model.eval()
    with torch.no_grad():
        test_pred = torch.sigmoid(ft_model.forward_batch(test_d, test_g))
    metrics = auc_aupr(test_y.tolist(), test_pred.tolist())
    per_drug = {}
    for drug in sorted(set(test_drugs)):
        ids = [i for i, d in enumerate(test_drugs) if d == drug]
        drug_metrics = auc_aupr(test_y[ids].tolist(), test_pred[ids].tolist())
        labels = test_y[ids].tolist()
        drug_metrics.update({
            "n": len(ids),
            "positives": int(sum(labels)),
            "negatives": int(len(labels) - sum(labels)),
            "evidence_supported": bool(any(test_supported[i] for i in ids)),
            "evidence_source_drugs": sorted(set(test_sources[i] for i in ids if test_sources[i])),
        })
        valid_gates = [test_gates[i] for i in ids if test_gates[i] is not None]
        if valid_gates:
            gate_tensor = torch.tensor(valid_gates, dtype=torch.float32)
            drug_metrics["mean_gate"] = float(gate_tensor.mean())
            drug_metrics["mean_gate_by_pathway"] = gate_tensor.mean(dim=0).tolist()
        per_drug[drug] = drug_metrics
    valid_auc = [m["auc"] for m in per_drug.values() if m["auc"] == m["auc"]]
    valid_aupr = [m["aupr"] for m in per_drug.values() if m["aupr"] == m["aupr"]]
    metrics["macro_auc"] = float(sum(valid_auc) / len(valid_auc)) if valid_auc else float("nan")
    metrics["macro_aupr"] = float(sum(valid_aupr) / len(valid_aupr)) if valid_aupr else float("nan")
    metrics["per_drug"] = per_drug
    metrics["test_predictions"] = test_pred.tolist()
    metrics["test_labels"] = test_y.tolist()
    metrics["test_drugs"] = test_drugs
    metrics["test_patient_ids"] = test_patient_ids
    metrics["test_gate_values"] = test_gates
    metrics["test_evidence_supported"] = test_supported
    metrics["test_evidence_source_drugs"] = test_sources
    # Read-only collapse diagnostics. These are computed after all training
    # and prediction, so they cannot alter optimization or RNG consumption.
    def summarize_representation(values: torch.Tensor) -> dict:
        values = values.detach().float().cpu()
        feature_sd = values.std(dim=0, unbiased=False) if values.size(0) > 1 else torch.zeros(values.size(-1))
        norms = values.norm(dim=-1)
        return {
            "shape": list(values.shape),
            "across_sample_feature_sd_mean": float(feature_sd.mean()),
            "across_sample_feature_sd_max": float(feature_sd.max()),
            "sample_l2_norm_mean": float(norms.mean()),
            "sample_l2_norm_sd": float(norms.std(unbiased=False)),
        }

    with torch.no_grad():
        drug_pooled = torch.stack([value.mean(dim=0) for value in test_d])
        gene_pooled = torch.stack([value.mean(dim=0) for value in test_g])
        interaction = ft_model.interaction.forward_padded(test_d, test_g)
        valid = interaction["node_mask"]
        valid_float = valid.unsqueeze(-1).to(interaction["z"])
        latent_pooled = (interaction["z"] * valid_float).sum(dim=1) / valid_float.sum(dim=1).clamp_min(1.0)
        padding_mask = ~valid
        frozen_readout = ft_model.frozen_readout(interaction["z"], key_padding_mask=padding_mask)
        trainable_readout = ft_model.trainable_readout(interaction["z"], key_padding_mask=padding_mask)
        pair_counts = torch.tensor(
            [drug.size(0) * gene.size(0) for drug, gene in zip(test_d, test_g)],
            dtype=torch.float32, device=device,
        ).clamp_min(1.0)
        edge_density = (interaction["A"] > 0).sum(dim=(1, 2)).float() / (2.0 * pair_counts)
        representation_diagnostics = {
            "drug_node_mean": summarize_representation(drug_pooled),
            "gene_node_mean": summarize_representation(gene_pooled),
            "interaction_latent_mean": summarize_representation(latent_pooled),
            "frozen_readout": summarize_representation(frozen_readout),
            "trainable_readout": summarize_representation(trainable_readout),
            "logit": summarize_representation(torch.logit(test_pred.clamp(1e-7, 1 - 1e-7)).unsqueeze(-1)),
            "prediction": summarize_representation(test_pred.unsqueeze(-1)),
            "interaction_edge_density_mean": float(edge_density.mean()),
            "interaction_edge_density_sd": float(edge_density.std(unbiased=False)),
        }
    metrics["representation_diagnostics"] = representation_diagnostics
    if evidence_gate is not None and evidence_gate.transfer_scale is not None:
        metrics["transfer_scale"] = float(evidence_gate.transfer_scale.detach().cpu())
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tier3.yaml")
    parser.add_argument("--device", default=None, help="cuda | cpu; default: cuda if available")
    parser.add_argument("--label", default="B2B-Net", help="name tag for this run, used in printed comparisons")
    parser.add_argument("--results_out", default=None,
                         help="optional path to dump per-seed AUC/AUPR as JSON (used by run_comparison.py)")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_stage3] device={device}")

    tier2_ckpt = cfg["tier2_checkpoint"]
    if not Path(tier2_ckpt).exists():
        raise FileNotFoundError(f"{tier2_ckpt} not found -- run train_stage2.py first.")
    (core, gse, bridge_bias, pathway_to_genes, cfg2, fragment_embedder,
     evidence_gate, evidence_coverage, conditioned_evidence) = load_tier2(tier2_ckpt, device)
    node_dim = cfg2["node_dim"]
    variant = cfg2["node_init"]["variant"]

    tier1_model = None
    if variant in ("bridge_attention", "bridge_mean", "evidence_gated"):
        tier1_model = load_tier1_model(cfg2["node_init"]["tier1_checkpoint"], device)

    n_seeds = cfg["train"]["n_seeds"]
    aucs, auprs, seed_metrics = [], [], []
    seed_start = int(cfg["train"].get("seed_start", 0))
    seeds = list(range(seed_start, seed_start + n_seeds))
    for seed in seeds:
        metrics = run_one_seed(cfg, core, gse, bridge_bias, pathway_to_genes, node_dim, variant, seed, tier1_model,
                                device, fragment_embedder, evidence_gate, evidence_coverage, conditioned_evidence)
        primary = cfg["eval"].get("primary_metric", "macro_auc")
        aucs.append(metrics[primary])
        auprs.append(metrics["aupr"])
        seed_metrics.append(metrics)
        print(f"[seed {seed}] macro_AUC={metrics['macro_auc']:.4f} pooled_AUC={metrics['auc']:.4f} AUPR={metrics['aupr']:.4f}")

    print(f"\n[train_stage3] {args.label} AUC over {n_seeds} seeds: "
          f"mean={sum(aucs)/len(aucs):.4f} min={min(aucs):.4f} max={max(aucs):.4f}")

    if args.results_out:
        import json

        out_path = Path(args.results_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"label": args.label, "variant": variant, "primary_metric": cfg["eval"].get("primary_metric", "macro_auc"), "seeds": seeds, "aucs": aucs, "auprs": auprs, "seed_metrics": seed_metrics}, indent=2),
                             encoding="utf-8")
        print(f"[train_stage3] saved per-seed results to {out_path}")

    compare_csv = cfg["eval"].get("compare_against_scores_csv")
    if compare_csv:
        import csv

        with open(compare_csv, newline="", encoding="utf-8") as f:
            other_scores = [float(row[0]) for row in csv.reader(f)]
        result = compare_methods(aucs, other_scores, min_seeds=10)
        print(format_result(args.label, "DeepSADR-goc", result))
    else:
        print("[train_stage3] eval.compare_against_scores_csv not set -- skipping the paired significance "
              "test against DeepSADR-goc (Muc 7.3). Supply a one-AUC-per-line CSV, seed-aligned with the "
              "run above, to get the bootstrap CI + Wilcoxon comparison.")


if __name__ == "__main__":
    main()
