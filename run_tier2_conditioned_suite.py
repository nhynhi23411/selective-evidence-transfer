"""Run aligned Tier-2 held-out evaluations for conditioned evidence controls."""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="configs/drug_conditioned_tier2_eval_suite.yaml")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    suite = yaml.safe_load(Path(args.suite).read_text(encoding="utf-8"))
    if args.condition not in suite["conditions"]:
        raise ValueError(f"unknown condition {args.condition!r}")
    base = yaml.safe_load(Path(suite["base_config"]).read_text(encoding="utf-8"))
    root = Path(suite["output_dir"]) / ("smoke" if args.smoke else "") / args.condition
    seeds = [int(suite["seed_start"])] if args.smoke else list(range(
        int(suite["seed_start"]), int(suite["seed_start"]) + int(suite["n_seeds"])
    ))
    metrics = []
    for run_index, seed in enumerate(seeds):
        run_dir = root / f"seed_{seed}"
        checkpoint = run_dir / "tier2.pt"
        eval_path = checkpoint.with_suffix(".eval.json")
        cfg = copy.deepcopy(base)
        cfg["node_init"]["evidence_mode"] = suite["conditions"][args.condition]
        cfg["node_init"]["ablation_seed"] = int(suite["ablation_seed"])
        cfg["train"]["seed"] = seed
        cfg["train"]["split_seed"] = seed
        cfg["train"]["eval_frac"] = float(suite["eval_frac"])
        cfg["train"]["split_protocol"] = suite.get("split_protocol", "stratified_random")
        if cfg["train"]["split_protocol"] == "heldout_drug_cv":
            cfg["train"]["split_fold"] = run_index
            cfg["train"]["n_folds"] = int(suite["n_folds"])
            cfg["train"]["fold_seed"] = int(suite.get("fold_seed", 20260822))
        cfg["train"]["checkpoint_out"] = checkpoint.as_posix()
        if args.smoke:
            cfg["train"]["epochs"] = 1
            cfg["data"]["max_rows"] = 2048
        run_dir.mkdir(parents=True, exist_ok=True)
        resolved = run_dir / "tier2.resolved.yaml"
        resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        if args.force or not eval_path.exists():
            subprocess.run([
                sys.executable, "-u", "train_stage2.py", "--config", str(resolved),
                "--device", args.device,
            ], check=True)
        metrics.append(json.loads(eval_path.read_text(encoding="utf-8")))
    payload = {"condition": args.condition, "seeds": seeds, "seed_metrics": metrics}
    output = root / "results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[tier2-suite] saved {output}")


if __name__ == "__main__":
    main()
