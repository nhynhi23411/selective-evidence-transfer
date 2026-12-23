"""Prepare/run true held-out-drug experiments across frozen architectures."""
from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml


def load_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def dump_yaml(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def run(command: list[str]) -> None:
    print("[shift-suite]", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def slug(value: str) -> str:
    return value.strip().lower().replace(" ", "_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="configs/heldout_drug_suite.yaml")
    parser.add_argument("--targets", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    suite = load_yaml(Path(args.suite))
    base3 = load_yaml(Path(suite["base_tier3_config"]))
    targets = args.targets or suite["targets"]
    methods = args.methods or list(suite["methods"])
    unknown = sorted(set(methods) - set(suite["methods"]))
    if unknown:
        raise ValueError(f"unknown methods: {unknown}")

    root = Path(suite["output_dir"])
    for target in targets:
        for method in methods:
            out = root / slug(target) / method
            checkpoint = out / "tier2.pt"
            results = out / "results.json"

            cfg2 = load_yaml(Path(suite["methods"][method]["tier2_config"]))
            cfg2["data"]["exclude_drugs"] = [target]
            cfg2["train"]["checkpoint_out"] = str(checkpoint).replace("\\", "/")
            cfg2_path = out / "tier2.resolved.yaml"
            dump_yaml(cfg2_path, cfg2)

            cfg3 = copy.deepcopy(base3)
            cfg3["tier2_checkpoint"] = str(checkpoint).replace("\\", "/")
            cfg3["train"]["split_protocol"] = "held_out_drug"
            cfg3["train"]["held_out_drug"] = target
            cfg3["train"]["stratify_by_drug"] = False
            cfg3_path = out / "tier3.resolved.yaml"
            dump_yaml(cfg3_path, cfg3)

            if args.prepare_only:
                print(f"[shift-suite] prepared {target} / {method}", flush=True)
                continue
            if args.force or not checkpoint.exists():
                run([sys.executable, "-u", "train_stage2.py", "--config", str(cfg2_path),
                     "--device", args.device])
            if args.force or not results.exists():
                run([sys.executable, "-u", "train_stage3.py", "--config", str(cfg3_path),
                     "--device", args.device, "--label", f"{method}_{slug(target)}",
                     "--results_out", str(results)])


if __name__ == "__main__":
    main()
