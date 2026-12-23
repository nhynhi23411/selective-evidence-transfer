"""Run the aligned coverage/evidence negative-control suite with resume support."""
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
    print("[suite]", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="configs/ablation_suite.yaml")
    parser.add_argument("--only", nargs="*", default=None, help="variant names; default is all")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="1 Tier-2 epoch, 256 rows, 1 Tier-3 seed/epoch")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    suite = load_yaml(Path(args.suite))
    base2 = load_yaml(Path(suite["base_tier2_config"]))
    base3 = load_yaml(Path(suite["base_tier3_config"]))
    root = Path(suite["output_dir"])
    if args.smoke:
        root = root / "smoke"
    requested = args.only or list(suite["variants"])
    unknown = sorted(set(requested) - set(suite["variants"]))
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")

    for name in requested:
        spec = suite["variants"][name]
        variant_dir = root / name
        checkpoint = variant_dir / "tier2.pt"
        results = variant_dir / "results.json"

        reusable = spec.get("reuse_tier2_checkpoint")
        if reusable and not args.smoke:
            checkpoint = Path(reusable)
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
        else:
            cfg2 = load_yaml(Path(spec["tier2_config"])) if spec.get("tier2_config") else copy.deepcopy(base2)
            if "evidence_coverage" in spec or "evidence_mode" in spec:
                cfg2["node_init"]["evidence_coverage"] = spec.get("evidence_coverage", "observed")
                cfg2["node_init"]["evidence_mode"] = spec.get("evidence_mode", "observed")
                cfg2["node_init"]["coverage_severity"] = float(spec.get("coverage_severity", 1.0))
                cfg2["node_init"]["evidence_severity"] = float(spec.get("evidence_severity", 1.0))
                cfg2["node_init"]["ablation_seed"] = int(suite["ablation_seed"])
            cfg2["train"]["checkpoint_out"] = str(checkpoint).replace("\\", "/")
            if args.smoke:
                cfg2["train"]["epochs"] = 1
                cfg2["data"]["max_rows"] = 256
            cfg2_path = variant_dir / "tier2.resolved.yaml"
            dump_yaml(cfg2_path, cfg2)
            if args.force or not checkpoint.exists():
                run([sys.executable, "-u", "train_stage2.py", "--config", str(cfg2_path), "--device", args.device])
            else:
                print(f"[suite] reuse {checkpoint}", flush=True)

        cfg3 = copy.deepcopy(base3)
        cfg3["tier2_checkpoint"] = str(checkpoint).replace("\\", "/")
        if args.smoke:
            cfg3["train"]["epochs"] = 1
            cfg3["train"]["n_seeds"] = 1
        cfg3_path = variant_dir / "tier3.resolved.yaml"
        dump_yaml(cfg3_path, cfg3)
        if args.force or not results.exists():
            run([
                sys.executable,
                "-u",
                "train_stage3.py",
                "--config",
                str(cfg3_path),
                "--device",
                args.device,
                "--label",
                name,
                "--results_out",
                str(results),
            ])
        else:
            print(f"[suite] reuse {results}", flush=True)


if __name__ == "__main__":
    main()
