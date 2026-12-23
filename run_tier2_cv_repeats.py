"""Run repeated training seeds over fixed drug-disjoint CV folds."""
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
    parser.add_argument("--suite", default="configs/pretrained_pair_cv_repeats.yaml")
    parser.add_argument("--method", required=True)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Resolve and validate every run config without starting training.",
    )
    args = parser.parse_args()
    suite = yaml.safe_load(Path(args.suite).read_text(encoding="utf-8"))
    if args.method not in suite["methods"]:
        raise ValueError(f"unknown method {args.method!r}")
    method = suite["methods"][args.method]
    base = yaml.safe_load(Path(method["base_config"]).read_text(encoding="utf-8"))
    split_protocol = suite.get("split_protocol", "heldout_drug_cv")
    root = Path(suite["output_dir"]) / args.method
    runs = []
    resolved_runs = []
    folds = ([args.fold] if args.fold is not None else range(int(suite["n_folds"])))
    for fold in folds:
        if not 0 <= fold < int(suite["n_folds"]):
            raise ValueError(f"fold {fold} outside configured range")
        for repeat in range(int(suite["n_repeats"])):
            train_seed = int(suite["train_seed_start"]) + repeat
            run_dir = root / f"fold_{fold}" / f"seed_{train_seed}"
            checkpoint = run_dir / "tier2.pt"
            eval_path = checkpoint.with_suffix(".eval.json")
            cfg = copy.deepcopy(base)
            cfg["node_init"]["evidence_mode"] = method["evidence_mode"]
            cfg["node_init"]["ablation_seed"] = int(suite["ablation_seed"])
            cfg["train"].update({
                "seed": train_seed,
                "split_seed": int(suite["fold_seed"]),
                "fold_seed": int(suite["fold_seed"]),
                "split_protocol": split_protocol,
                "split_fold": fold,
                "n_folds": int(suite["n_folds"]),
                "eval_frac": float(suite["eval_frac"]),
                "checkpoint_out": checkpoint.as_posix(),
            })
            if split_protocol == "scaffold_group_cv":
                manifest = suite.get("scaffold_manifest")
                if not manifest:
                    raise ValueError("scaffold_group_cv suite requires scaffold_manifest")
                cfg["train"]["scaffold_manifest"] = manifest
            run_dir.mkdir(parents=True, exist_ok=True)
            resolved = run_dir / "tier2.resolved.yaml"
            resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            resolved_runs.append({
                "fold": fold,
                "repeat": repeat,
                "train_seed": train_seed,
                "config": resolved.as_posix(),
                "split_protocol": split_protocol,
                "scaffold_manifest": cfg["train"].get("scaffold_manifest"),
            })
            if args.dry_run:
                continue
            if args.force or not eval_path.exists():
                subprocess.run([
                    sys.executable, "-u", "train_stage2.py", "--config", str(resolved),
                    "--device", args.device,
                ], check=True)
            runs.append({
                "fold": fold, "repeat": repeat, "train_seed": train_seed,
                "metrics": json.loads(eval_path.read_text(encoding="utf-8")),
            })
    root.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        payload = {
            "method": args.method,
            "fold": args.fold,
            "dry_run": True,
            "runs": resolved_runs,
        }
        filename = (
            f"fold_{args.fold}.dry_run.json"
            if args.fold is not None else "dry_run_manifest.json"
        )
        (root / filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[cv-repeats] dry-run saved {root / filename}", flush=True)
        return
    payload = {"method": args.method, "fold": args.fold, "runs": runs}
    filename = f"fold_{args.fold}.results.json" if args.fold is not None else "results.json"
    (root / filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[cv-repeats] saved {root / filename}", flush=True)


if __name__ == "__main__":
    main()
