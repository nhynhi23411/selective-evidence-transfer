"""Stage 1 training: Tier-1 binding pretraining (de cuong Muc 5, Giai doan 1).

Usage:
    python train_stage1.py --config configs/tier1.yaml
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from b2bnet.data.tier1_dataset import BindingDBQuadrupletDataset, collate_tier1, make_synthetic_tier1
from b2bnet.models.tier1_model import MODALITIES, Tier1Model
from b2bnet.modules.encoders import build_encoder


def build_model(cfg: dict) -> Tier1Model:
    if cfg["encoder_kind"] == "hf":
        encoders = {m: build_encoder("hf", model_name=cfg["encoders_hf"][m]) for m in MODALITIES}
    else:
        encoders = {m: build_encoder("hash", out_dim=64) for m in MODALITIES}
    return Tier1Model(
        encoders, shared_dim=cfg["shared_dim"], use_modality_dropout=cfg["use_modality_dropout"],
        dropout_kwargs=cfg.get("dropout", {}),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tier1.yaml")
    parser.add_argument("--device", default=None, help="cuda | cpu; default: cuda if available")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_stage1] device={device}")

    random.seed(cfg["train"]["seed"])
    torch.manual_seed(cfg["train"]["seed"])

    if cfg["data"]["csv_path"]:
        dataset = BindingDBQuadrupletDataset(csv_path=cfg["data"]["csv_path"],
                                             max_rows=cfg["data"].get("max_rows"))
    else:
        print("[train_stage1] data.csv_path is null -> using synthetic BindingDB-shaped data "
              "(architecture/plumbing check only, NOT a real pretraining run)")
        dataset = make_synthetic_tier1(n=cfg["data"]["synthetic_n"], seed=cfg["train"]["seed"])

    loader = DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=True, collate_fn=collate_tier1)
    model = build_model(cfg).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

    lw = cfg["loss_weights"]
    for epoch in range(cfg["train"]["epochs"]):
        epoch_losses = {"total": 0.0, "l_vol": 0.0, "l_bi": 0.0, "l_ic50": 0.0}
        n_batches = 0
        for batch, ic50_labels in loader:
            ic50_labels = ic50_labels.to(device)
            opt.zero_grad()
            losses = model.compute_losses(
                batch, ic50_labels, lambda1=lw["lambda1"], lambda2=lw["lambda2"], lambda3=lw["lambda3"],
                gramian_temperature=cfg["gramian_temperature"],
            )
            losses["total"].backward()
            opt.step()
            for k in epoch_losses:
                epoch_losses[k] += float(losses[k])
            n_batches += 1
        avg = {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}
        print(f"[epoch {epoch+1}/{cfg['train']['epochs']}] "
              f"total={avg['total']:.4f} l_vol={avg['l_vol']:.4f} l_bi={avg['l_bi']:.4f} l_ic50={avg['l_ic50']:.4f}")

    out_path = Path(cfg["train"]["checkpoint_out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": cfg}, out_path)
    print(f"[train_stage1] saved checkpoint to {out_path}")

    import json

    results_path = out_path.with_suffix(".results.json")
    results_path.write_text(json.dumps({"final_epoch_losses": avg}, indent=2), encoding="utf-8")
    print(f"[train_stage1] saved final-epoch losses to {results_path}")


if __name__ == "__main__":
    main()
