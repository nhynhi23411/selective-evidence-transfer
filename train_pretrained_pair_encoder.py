"""Train an IC50-supervised pair encoder with scaffold-disjoint evaluation."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

from b2bnet.modules.pretrained_pair_encoder import PretrainedPairEncoder


def canonical(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def scaffold_key(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
    value = Chem.MolToSmiles(scaffold, canonical=True) if scaffold.GetNumAtoms() else ""
    return value or f"ACYCLIC::{smiles}"


def split_indices(groups: np.ndarray, seed: int):
    all_indices = np.arange(len(groups))
    first = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_val, test = next(first.split(all_indices, groups=groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.1764705882, random_state=seed + 1)
    train_rel, val_rel = next(second.split(train_val, groups=groups[train_val]))
    train, val = train_val[train_rel], train_val[val_rel]
    assert not (set(groups[train]) & set(groups[val]))
    assert not (set(groups[train]) & set(groups[test]))
    assert not (set(groups[val]) & set(groups[test]))
    return train, val, test


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    result = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist(),
    }
    try:
        result["macro_ovr_auc"] = float(roc_auc_score(
            labels, probabilities, multi_class="ovr", average="macro"
        ))
    except ValueError:
        result["macro_ovr_auc"] = float("nan")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="checkpoints/pretrained_embedding_cache/embeddings.pt")
    parser.add_argument("--output_dir", default="checkpoints/pretrained_pair_encoder")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.use_deterministic_algorithms(True)

    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    drug_index = {key: index for index, key in enumerate(cache["drug_keys"])}
    protein_index = {str(key): index for index, key in enumerate(cache["protein_keys"])
                     if pd.notna(key)}
    frame = pd.read_csv(
        "data_real/tier1_training.csv", usecols=["smiles", "protein_id", "ic50_class"]
    )
    frame = frame[frame.ic50_class.isin([0, 1, 2])].dropna(subset=["protein_id"]).copy()
    frame["canonical_smiles"] = frame.smiles.map(canonical)
    frame = frame[
        frame.canonical_smiles.isin(drug_index) & frame.protein_id.astype(str).isin(protein_index)
    ].copy()
    if args.smoke:
        # Keep full scaffold diversity but cap observations deterministically.
        frame = frame.sample(min(4096, len(frame)), random_state=args.seed)
        args.epochs = min(args.epochs, 2)
    frame["scaffold"] = frame.canonical_smiles.map(scaffold_key)
    frame = frame.reset_index(drop=True)
    drug_ids = torch.tensor([drug_index[value] for value in frame.canonical_smiles], dtype=torch.long)
    protein_ids = torch.tensor([protein_index[str(value)] for value in frame.protein_id], dtype=torch.long)
    labels = torch.tensor(frame.ic50_class.astype(int).to_numpy(), dtype=torch.long)
    groups = frame.scaffold.to_numpy()
    train_idx, val_idx, test_idx = split_indices(groups, args.seed)
    drug_embeddings = cache["drug_embeddings"].float().to(device)
    protein_embeddings = cache["protein_embeddings"].float().to(device)
    class_counts = torch.bincount(labels[train_idx], minlength=3).float()
    class_weights = (class_counts.sum() / class_counts.clamp_min(1.0)).to(device)
    class_weights = class_weights / class_weights.mean()

    modes = ("protein_only", "drug_only", "pair")
    results, best_pair_state, best_protein_state = {}, None, None
    for mode in modes:
        torch.manual_seed(args.seed)
        model = PretrainedPairEncoder(
            drug_dim=drug_embeddings.size(1), protein_dim=protein_embeddings.size(1)
        ).to(device)
        if mode == "pair" and best_protein_state is not None:
            model.load_state_dict(best_protein_state)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        # Epoch zero is a valid candidate. For pair mode it is exactly the
        # selected protein-only model because interaction_scale=0.
        model.eval()
        with torch.no_grad():
            initial_ids = torch.tensor(val_idx, dtype=torch.long)
            initial_logits, _ = model(
                drug_embeddings[drug_ids[initial_ids].to(device)],
                protein_embeddings[protein_ids[initial_ids].to(device)], mode=mode,
            )
            initial_probability = torch.softmax(initial_logits, dim=-1).cpu().numpy()
        initial_metrics = metrics(labels[initial_ids].numpy(), initial_probability)
        best_state = copy.deepcopy(model.state_dict())
        best_val = initial_metrics["macro_f1"]
        history = [{"epoch": 0, "loss": None, **initial_metrics}]
        train_tensor = torch.tensor(train_idx, dtype=torch.long)
        for epoch in range(args.epochs):
            model.train()
            generator = torch.Generator(device="cpu").manual_seed(args.seed * 1000 + epoch)
            order = train_tensor[torch.randperm(len(train_tensor), generator=generator)]
            losses = []
            for start in range(0, len(order), args.batch_size):
                ids = order[start:start + args.batch_size]
                d = drug_embeddings[drug_ids[ids].to(device)]
                p = protein_embeddings[protein_ids[ids].to(device)]
                y = labels[ids].to(device)
                optimizer.zero_grad()
                logits, _ = model(d, p, mode=mode)
                loss = torch.nn.functional.cross_entropy(logits, y, weight=class_weights)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                ids = torch.tensor(val_idx, dtype=torch.long)
                logits, _ = model(
                    drug_embeddings[drug_ids[ids].to(device)],
                    protein_embeddings[protein_ids[ids].to(device)], mode=mode,
                )
                probability = torch.softmax(logits, dim=-1).cpu().numpy()
            val_metrics = metrics(labels[ids].numpy(), probability)
            history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), **val_metrics})
            if val_metrics["macro_f1"] > best_val:
                best_val = val_metrics["macro_f1"]
                best_state = copy.deepcopy(model.state_dict())
            print(f"[pair:{mode}] epoch={epoch+1} loss={np.mean(losses):.4f} "
                  f"val_f1={val_metrics['macro_f1']:.4f} val_auc={val_metrics['macro_ovr_auc']:.4f}", flush=True)
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            ids = torch.tensor(test_idx, dtype=torch.long)
            logits, latent = model(
                drug_embeddings[drug_ids[ids].to(device)],
                protein_embeddings[protein_ids[ids].to(device)], mode=mode,
            )
            probability = torch.softmax(logits, dim=-1).cpu().numpy()
        results[mode] = {
            "best_val_macro_f1": best_val,
            "test": metrics(labels[ids].numpy(), probability),
            "history": history,
            "latent_feature_sd_mean": float(latent.float().std(dim=0, unbiased=False).mean().cpu()),
        }
        if mode == "pair":
            best_pair_state = best_state
        elif mode == "protein_only":
            best_protein_state = best_state

    split_manifest = {
        "seed": args.seed,
        "rows": len(frame),
        "train_rows": len(train_idx), "val_rows": len(val_idx), "test_rows": len(test_idx),
        "train_scaffolds": len(set(groups[train_idx])),
        "val_scaffolds": len(set(groups[val_idx])),
        "test_scaffolds": len(set(groups[test_idx])),
        "train_classes": torch.bincount(labels[train_idx], minlength=3).tolist(),
        "val_classes": torch.bincount(labels[val_idx], minlength=3).tolist(),
        "test_classes": torch.bincount(labels[test_idx], minlength=3).tolist(),
        "test_compound_hash": hashlib.sha256(
            "\n".join(sorted(set(frame.canonical_smiles.iloc[test_idx]))).encode()
        ).hexdigest(),
        "scaffold_overlap": False,
    }
    checkpoint = {
        "model_state": best_pair_state,
        "model_config": {
            "drug_dim": int(drug_embeddings.size(1)),
            "protein_dim": int(protein_embeddings.size(1)),
            "hidden_dim": 128, "latent_dim": 64, "num_classes": 3, "dropout": 0.1,
        },
        "cache_path": args.cache,
        "drug_model": cache["drug_model"],
        "protein_model": cache["protein_model"],
        "split_manifest": split_manifest,
    }
    torch.save(checkpoint, output / "pair_encoder.pt")
    report = {"split": split_manifest, "results": results}
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"split": split_manifest, "test": {
        mode: value["test"] for mode, value in results.items()
    }}, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
