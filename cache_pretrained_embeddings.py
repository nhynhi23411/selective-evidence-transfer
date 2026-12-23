"""Cache frozen MolFormer/ESM-2 inputs without reading response labels."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem
from transformers import AutoModel, AutoTokenizer


def canonical(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def mean_pool(output, attention_mask: torch.Tensor) -> torch.Tensor:
    tokens = output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).to(tokens)
    return (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


@torch.no_grad()
def encode(items, model_name: str, batch_size: int, max_length: int,
           device: torch.device, trust_remote_code: bool = False,
           use_autocast: bool = True):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model_kwargs = {"trust_remote_code": trust_remote_code}
    if "MoLFormer" in model_name:
        model_kwargs["deterministic_eval"] = True
    model = AutoModel.from_pretrained(model_name, **model_kwargs).to(device).eval()
    vectors = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        tokens = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True,
            max_length=max_length,
        ).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda" and use_autocast):
            output = model(**tokens)
            pooled = mean_pool(output, tokens["attention_mask"])
        vectors.append(pooled.float().cpu())
        print(f"[cache] {model_name}: {min(start + len(batch), len(items))}/{len(items)}", flush=True)
    result = torch.cat(vectors, dim=0) if vectors else torch.empty(0, model.config.hidden_size)
    if not torch.isfinite(result).all():
        invalid_rows = int((~torch.isfinite(result)).any(dim=1).sum())
        raise FloatingPointError(
            f"{model_name} produced non-finite embeddings for {invalid_rows}/{len(result)} rows"
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="checkpoints/pretrained_embedding_cache")
    parser.add_argument("--max_drugs", type=int, default=None)
    parser.add_argument("--response_csv", nargs="+",
                        default=["data_real/tier2_cell_line.csv",
                                 "data_real/tier3_patient.csv"],
                        help="Response tables whose drugs must be embedded.")
    parser.add_argument("--max_proteins", type=int, default=None)
    parser.add_argument("--drug_model", default="ibm/MoLFormer-XL-both-10pct")
    parser.add_argument("--protein_model", default="facebook/esm2_t6_8M_UR50D")
    parser.add_argument("--drug_batch_size", type=int, default=32)
    parser.add_argument("--protein_batch_size", type=int, default=4)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Tier-1 supplies all training compounds/proteins. Response datasets only
    # supply inference-time SMILES; no response/IC50 outcome column is read.
    frame = pd.read_csv(
        "data_real/tier1_training.csv",
        usecols=["smiles", "protein_id", "protein_seq"],
    )
    drug_frame = frame[["smiles"]].drop_duplicates().copy()
    response_sources = []
    for response_path in args.response_csv:
        path = Path(response_path)
        if not path.exists():
            continue
        header = pd.read_csv(path, nrows=0).columns
        smiles_column = "drug_smiles" if "drug_smiles" in header else ("smiles" if "smiles" in header else None)
        if smiles_column is None:
            continue
        response_drugs = pd.read_csv(path, usecols=[smiles_column]).rename(columns={smiles_column: "smiles"})
        drug_frame = pd.concat([drug_frame, response_drugs], ignore_index=True)
        response_sources.append(f"{response_path}:{smiles_column}")
    drug_frame["canonical_smiles"] = drug_frame.smiles.map(canonical)
    drug_frame = drug_frame.dropna().drop_duplicates("canonical_smiles").sort_values("canonical_smiles")
    protein_frame = (frame[["protein_id", "protein_seq"]].dropna(subset=["protein_id", "protein_seq"])
                     .drop_duplicates("protein_id")
                     .sort_values("protein_id"))
    if args.max_drugs is not None:
        drug_frame = drug_frame.head(args.max_drugs)
    if args.max_proteins is not None:
        protein_frame = protein_frame.head(args.max_proteins)

    drugs = drug_frame.canonical_smiles.tolist()
    proteins = protein_frame.protein_seq.astype(str).tolist()
    print(f"[cache] device={device}; drugs={len(drugs)}; proteins={len(proteins)}", flush=True)
    drug_vectors = encode(
        drugs, args.drug_model, args.drug_batch_size, 256, device,
        trust_remote_code=True, use_autocast=False,
    )
    protein_vectors = encode(
        proteins, args.protein_model, args.protein_batch_size, 1022, device
    )
    payload = {
        "drug_model": args.drug_model,
        "protein_model": args.protein_model,
        "drug_keys": drugs,
        "drug_embeddings": drug_vectors.half(),
        "protein_keys": [str(value) for value in protein_frame.protein_id.tolist()],
        "protein_embeddings": protein_vectors.half(),
    }
    torch.save(payload, output / "embeddings.pt")
    manifest = {
        "drug_model": args.drug_model,
        "protein_model": args.protein_model,
        "drug_count": len(drugs),
        "protein_count": len(proteins),
        "drug_dim": int(drug_vectors.size(1)),
        "protein_dim": int(protein_vectors.size(1)),
        "training_source": "data_real/tier1_training.csv",
        "inference_smiles_sources": response_sources,
        "response_labels_used": False,
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "drug_all_finite": bool(torch.isfinite(drug_vectors).all()),
        "protein_all_finite": bool(torch.isfinite(protein_vectors).all()),
        "drug_norm_mean": float(drug_vectors.norm(dim=1).mean()),
        "drug_norm_sd": float(drug_vectors.norm(dim=1).std(unbiased=False)),
        "protein_norm_mean": float(protein_vectors.norm(dim=1).mean()),
        "protein_norm_sd": float(protein_vectors.norm(dim=1).std(unbiased=False)),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    random.seed(0)
    torch.manual_seed(0)
    main()
