"""Inference-only evidence corruption on one observed-trained Tier-2 checkpoint.

For every seed, Stage 3 is fitted exactly once with observed evidence.  The
resulting patient model and split are then frozen while only the Tier-2
binding-derived pathway evidence is changed at test time.  This isolates
test-time sensitivity/reliability from representation relearning.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from b2bnet.ablation import apply_evidence_ablation, prepare_evidence_ablation
from b2bnet.data.tier3_dataset import PatientDataset, make_synthetic_tier3
from b2bnet.eval.metrics import auc_aupr
from b2bnet.models.tier3_model import PatientFineTuneModel, tier3_loss
from b2bnet.pipeline_utils import make_drug_node_features, make_gene_node_features
from train_stage3 import load_tier1_model, load_tier2


CONDITIONS = {
    "observed": ("observed", 0.0),
    "noise_025": ("gaussian_noise", 0.25),
    "noise_050": ("gaussian_noise", 0.50),
    "noise_075": ("gaussian_noise", 0.75),
    "noise_100": ("gaussian_noise", 1.00),
    "shuffle_025": ("pathway_shuffle", 0.25),
    "shuffle_050": ("pathway_shuffle", 0.50),
    "shuffle_075": ("pathway_shuffle", 0.75),
    "shuffle_100": ("pathway_shuffle", 1.00),
    "removal_025": ("dropout", 0.25),
    "removal_050": ("dropout", 0.50),
    "removal_075": ("dropout", 0.75),
    "removal_100": ("dropout", 1.00),
}


def set_deterministic(seed: int) -> None:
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


def evaluate_condition(ft_model, test_d, test_g, test_y, test_drugs,
                       test_patient_ids, test_gates) -> dict:
    ft_model.eval()
    with torch.no_grad():
        logits = ft_model.forward_batch(test_d, test_g)
        prediction = torch.sigmoid(logits)
        sample_log_loss = F.binary_cross_entropy_with_logits(
            logits, test_y, reduction="none"
        )
    metrics = auc_aupr(test_y.tolist(), prediction.tolist())
    per_drug = {}
    for drug in sorted(set(test_drugs)):
        ids = [i for i, value in enumerate(test_drugs) if value == drug]
        current = auc_aupr(test_y[ids].tolist(), prediction[ids].tolist())
        labels = test_y[ids].tolist()
        current.update({
            "n": len(ids),
            "positives": int(sum(labels)),
            "negatives": int(len(labels) - sum(labels)),
        })
        valid_gates = [test_gates[i] for i in ids if test_gates[i] is not None]
        if valid_gates:
            gate_tensor = torch.tensor(valid_gates, dtype=torch.float32)
            current["mean_gate"] = float(gate_tensor.mean())
            current["mean_gate_by_pathway"] = gate_tensor.mean(dim=0).tolist()
        per_drug[drug] = current
    valid_auc = [value["auc"] for value in per_drug.values() if np.isfinite(value["auc"])]
    valid_aupr = [value["aupr"] for value in per_drug.values() if np.isfinite(value["aupr"])]
    metrics.update({
        "macro_auc": float(np.mean(valid_auc)),
        "macro_aupr": float(np.mean(valid_aupr)),
        "per_drug": per_drug,
        "test_predictions": prediction.tolist(),
        "test_logits": logits.tolist(),
        "test_sample_log_loss": sample_log_loss.tolist(),
        "test_labels": test_y.tolist(),
        "test_drugs": test_drugs,
        "test_patient_ids": test_patient_ids,
        "test_gate_values": test_gates,
    })
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fixed_checkpoint_audit_tier3.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", default="checkpoints/fixed_checkpoint_audit")
    parser.add_argument("--ablation_seed", type=int, default=20260822)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[inference-audit] device={device}", flush=True)
    loaded = load_tier2(cfg["tier2_checkpoint"], device)
    core, gse, observed_bias, pathway_to_genes, cfg2, fragment_embedder, evidence_gate, observed_coverage = loaded
    if evidence_gate is None:
        raise ValueError("the fixed checkpoint has no evidence gate")
    variant = cfg2["node_init"]["variant"]
    node_dim = cfg2["node_dim"]
    tier1_model = load_tier1_model(cfg2["node_init"]["tier1_checkpoint"], device)

    condition_biases = {}
    for name, (mode, severity) in CONDITIONS.items():
        state = prepare_evidence_ablation(
            observed_bias, mode, args.ablation_seed + 1009, severity
        )
        condition_biases[name] = apply_evidence_ablation(observed_bias, state).detach()

    condition_names = list(CONDITIONS) + ["forced_alpha_zero"]
    by_condition = {name: [] for name in condition_names}
    seed_start = int(cfg["train"].get("seed_start", 0))
    seeds = list(range(seed_start, seed_start + int(cfg["train"]["n_seeds"])))

    for seed in seeds:
        set_deterministic(seed)
        if cfg["data"]["csv_path"]:
            dataset = PatientDataset(
                csv_path=cfg["data"]["csv_path"], max_rows=cfg["data"].get("max_rows")
            )
        else:
            dataset = make_synthetic_tier3(
                n=cfg["data"]["synthetic_n"],
                num_genes=cfg["data"]["synthetic_num_genes"], seed=seed,
            )
        train_ds, test_ds = dataset.split_train_test(
            train_frac=cfg["train"]["train_frac"], seed=seed,
            stratify_by_drug=cfg["train"].get("stratify_by_drug", True),
            protocol=cfg["train"].get("split_protocol", "random"),
            held_out_drug=cfg["train"].get("held_out_drug"),
            held_out_cancer=cfg["train"].get("held_out_cancer"),
        )
        ft_model = PatientFineTuneModel(
            core, ar_encoder_layers=cfg["ar_encoder_layers"],
            ar_decoder_sabs=cfg["ar_decoder_sabs"], dropout=cfg["dropout"],
        ).to(device)
        optimizer = torch.optim.AdamW(
            [parameter for parameter in ft_model.parameters() if parameter.requires_grad],
            lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"],
        )

        def featurize(examples, bias, coverage):
            drugs, genes, labels, names, ids, gates = [], [], [], [], [], []
            with torch.no_grad():
                for example in examples:
                    drug = make_drug_node_features(
                        tier1_model, example.drug_smiles, node_dim, variant=variant,
                        device=device, fragment_embedder=fragment_embedder,
                    )
                    gene, alpha = make_gene_node_features(
                        bias, gse, example.gene_expr, pathway_to_genes, variant=variant,
                        freeze_bridge_bias=True, drug_feats=drug, evidence_gate=evidence_gate,
                        evidence_coverage=coverage, return_gate=True,
                    )
                    drugs.append(drug)
                    genes.append(gene)
                    labels.append(example.response)
                    names.append(example.drug_name or example.drug_smiles)
                    ids.append(example.patient_id)
                    gates.append(alpha.detach().cpu().tolist())
            return drugs, genes, torch.tensor(labels, dtype=torch.float32, device=device), names, ids, gates

        # Fit once, exclusively on observed evidence.
        train_d, train_g, train_y, _, _, _ = featurize(
            train_ds.examples, observed_bias, observed_coverage
        )
        batch_size = int(cfg["train"]["batch_size"])
        for _ in range(int(cfg["train"]["epochs"])):
            permutation = torch.randperm(len(train_d)).tolist()
            for start in range(0, len(permutation), batch_size):
                indices = permutation[start:start + batch_size]
                optimizer.zero_grad()
                logits = ft_model.forward_batch(
                    [train_d[i] for i in indices], [train_g[i] for i in indices]
                )
                loss = tier3_loss(
                    logits, train_y[indices],
                    response_loss=cfg["train"].get("response_loss", "mse"),
                )
                loss.backward()
                optimizer.step()

        # Hold the trained patient model fixed while changing test evidence only.
        for name in condition_names:
            if name == "forced_alpha_zero":
                bias = observed_bias
                coverage = torch.zeros_like(observed_coverage)
            else:
                bias = condition_biases[name]
                coverage = observed_coverage
            test_features = featurize(test_ds.examples, bias, coverage)
            metrics = evaluate_condition(ft_model, *test_features)
            by_condition[name].append(metrics)
        print(
            f"[seed {seed}] " + " ".join(
                f"{name}={by_condition[name][-1]['macro_auc']:.4f}"
                for name in condition_names
            ), flush=True,
        )

    output = Path(args.output_dir)
    for name, seed_metrics in by_condition.items():
        aucs = [metrics["macro_auc"] for metrics in seed_metrics]
        auprs = [metrics["aupr"] for metrics in seed_metrics]
        payload = {
            "label": name,
            "variant": variant,
            "protocol": "fixed_observed_checkpoint_test_time_corruption",
            "primary_metric": "macro_auc",
            "seeds": seeds,
            "aucs": aucs,
            "auprs": auprs,
            "seed_metrics": seed_metrics,
        }
        condition_dir = output / name
        condition_dir.mkdir(parents=True, exist_ok=True)
        (condition_dir / "results.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        print(f"[inference-audit] {name}: mean macro-AUC={np.mean(aucs):.4f}", flush=True)


if __name__ == "__main__":
    main()
