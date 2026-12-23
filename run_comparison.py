"""Run and compare the 3 experimental configurations requested for the
paper's evaluation plan:

  Kieu 1 -- lam rieng moi bai (each paper reproduced separately):
            DeepSADR-goc (Tier 2/3 with node_init.variant=from_scratch,
            no Tier-1 knowledge at all) as the baseline patient-response
            number, plus GRAM-DTI-goc (Tier 1 alone, its own pretraining
            losses -- a full DTI/MoA benchmark table needs the labeled
            Yamanishi08/Hetionet/Activation/Inhibition datasets, which are
            not wired into this repo yet, see README).
  Kieu 2 -- gop lai kieu naive: B2B-Net with BRIDGE(k) = mean{...}, the
            original (pre-cai-tien) formula from the first draft proposal.
  Kieu 3 -- cai tien them: B2B-Net with BRIDGE(k) = PMA_bridge({...}),
            the tri-axis-adaptivity version now in the proposal doc.

All three share the exact same Tier-2/Tier-3 architecture code -- they only
differ in the `node_init.variant` config switch (models/b2bnet.py /
pipeline_utils.py). This is exactly the ablation axis the proposal's Muc
7.1/7.2 asks for, run here as a 3-way head-to-head instead of a full table.

Runs on synthetic data by default (configs/comparison/*.yaml) -- this
validates the pipeline and gives you a template, it does NOT produce a
meaningful scientific result. Point data.csv_path in each config at real
data (see README "Real data sources found") before trusting any number.

Usage:
    python run_comparison.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from b2bnet.eval.significance import compare_methods, format_result

PY = sys.executable
CFG_DIR = "configs/comparison"


def run(cmd: list[str], label: str) -> None:
    print(f"\n{'='*70}\n{label}\n{'='*70}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"{label} failed (exit {result.returncode}) -- see stderr above")


def load_results(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    # Shared Tier-1 checkpoint, needed by Kieu 2 and Kieu 3 (not Kieu 1).
    run([PY, "train_stage1.py", "--config", f"{CFG_DIR}/tier1_shared.yaml"],
        "Tier 1 pretraining (shared by Kieu 2 + Kieu 3)")
    tier1_results = load_results("checkpoints/comparison/tier1_shared.results.json")

    # ---- Kieu 1: DeepSADR-goc, GRAM-DTI-goc (each paper separately) -------
    run([PY, "train_stage2.py", "--config", f"{CFG_DIR}/kieu1_deepsadr_goc_tier2.yaml"],
        "Kieu 1a: DeepSADR-goc -- Tier 2")
    run([PY, "train_stage3.py", "--config", f"{CFG_DIR}/kieu1_deepsadr_goc_tier3.yaml",
         "--label", "Kieu1-DeepSADR-goc", "--results_out", "checkpoints/comparison/kieu1_results.json"],
        "Kieu 1a: DeepSADR-goc -- Tier 3")

    # ---- Kieu 2: gop lai kieu naive (BRIDGE-mean) --------------------------
    run([PY, "train_stage2.py", "--config", f"{CFG_DIR}/kieu2_gop_naive_tier2.yaml"],
        "Kieu 2: Gop lai (BRIDGE-mean) -- Tier 2")
    run([PY, "train_stage3.py", "--config", f"{CFG_DIR}/kieu2_gop_naive_tier3.yaml",
         "--label", "Kieu2-Gop-naive", "--results_out", "checkpoints/comparison/kieu2_results.json"],
        "Kieu 2: Gop lai (BRIDGE-mean) -- Tier 3")

    # ---- Kieu 3: cai tien them (BRIDGE-attention) --------------------------
    run([PY, "train_stage2.py", "--config", f"{CFG_DIR}/kieu3_cai_tien_tier2.yaml"],
        "Kieu 3: Cai tien them (BRIDGE-attention) -- Tier 2")
    run([PY, "train_stage3.py", "--config", f"{CFG_DIR}/kieu3_cai_tien_tier3.yaml",
         "--label", "Kieu3-Cai-tien", "--results_out", "checkpoints/comparison/kieu3_results.json"],
        "Kieu 3: Cai tien them (BRIDGE-attention) -- Tier 3")

    # ---- Final comparison table --------------------------------------------
    k1 = load_results("checkpoints/comparison/kieu1_results.json")
    k2 = load_results("checkpoints/comparison/kieu2_results.json")
    k3 = load_results("checkpoints/comparison/kieu3_results.json")

    print(f"\n{'='*70}\nSO SANH 3 KIEU (patient-response AUC, n_seeds={len(k1['aucs'])})\n{'='*70}")
    for k in (k1, k2, k3):
        aucs = k["aucs"]
        print(f"{k['label']:22s} variant={k['variant']:18s} "
              f"mean AUC={sum(aucs)/len(aucs):.4f}  min={min(aucs):.4f}  max={max(aucs):.4f}")

    print(f"\nTier-1 (GRAM-DTI-goc) final-epoch pretraining losses: {tier1_results['final_epoch_losses']}")

    print("\n--- Kiem dinh y nghia thong ke (Muc 7.3) ---")
    try:
        r12 = compare_methods(k2["aucs"], k1["aucs"], min_seeds=min(len(k1["aucs"]), 10))
        print(format_result(k2["label"], k1["label"], r12))
    except ValueError as e:
        print(f"{k2['label']} vs {k1['label']}: {e}")
    try:
        r13 = compare_methods(k3["aucs"], k1["aucs"], min_seeds=min(len(k1["aucs"]), 10))
        print(format_result(k3["label"], k1["label"], r13))
    except ValueError as e:
        print(f"{k3['label']} vs {k1['label']}: {e}")
    try:
        r23 = compare_methods(k3["aucs"], k2["aucs"], min_seeds=min(len(k2["aucs"]), 10))
        print(format_result(k3["label"], k2["label"], r23))
    except ValueError as e:
        print(f"{k3['label']} vs {k2['label']}: {e}")

    import yaml

    using_real_data = any(
        yaml.safe_load(open(f"{CFG_DIR}/{f}", encoding="utf-8")).get("data", {}).get("csv_path")
        for f in ("kieu1_deepsadr_goc_tier2.yaml", "kieu1_deepsadr_goc_tier3.yaml")
    )
    if using_real_data:
        print("\n[run_comparison] DONE -- ran on real data (data_real/*.csv). Check epoch counts/encoder_kind "
              "in configs/comparison/*.yaml before treating this as a final result -- undertrained runs can "
              "look statistically null even when the architecture difference is real.")
    else:
        print("\n[run_comparison] DONE -- reminder: synthetic data, pipeline check only, not a real result.")


if __name__ == "__main__":
    main()
