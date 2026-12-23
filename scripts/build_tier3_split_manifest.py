"""Create auditable split manifests for the clean Tier-3 patient cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from b2bnet.data.tier3_dataset import PatientDataset


def row_key(example) -> str:
    return f"{example.patient_id}|{example.drug_name}"


def digest(keys: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()


def describe(name: str, protocol: str, train, test, **parameters) -> dict:
    train_keys = [row_key(example) for example in train.examples]
    test_keys = [row_key(example) for example in test.examples]
    if set(train_keys) & set(test_keys):
        raise RuntimeError(f"overlapping rows in split {name}")

    def counts(examples, field: str) -> dict:
        return dict(sorted(Counter(getattr(example, field) for example in examples).items()))

    test_labels = [int(example.response) for example in test.examples]
    return {
        "name": name,
        "protocol": protocol,
        "parameters": parameters,
        "train_n": len(train),
        "test_n": len(test),
        "test_positives": sum(test_labels),
        "test_negatives": len(test_labels) - sum(test_labels),
        "train_hash": digest(train_keys),
        "test_hash": digest(test_keys),
        "train_rows": sorted(train_keys),
        "test_rows": sorted(test_keys),
        "test_drugs": counts(test.examples, "drug_name"),
        "test_cancers": counts(test.examples, "cancer_type"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data_real/tier3_patient_tcga_only.csv")
    parser.add_argument("--out-dir", default="checkpoints/tier3_tcga_clean_splits")
    parser.add_argument("--seed-start", type=int, default=40)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--min-cancer-test", type=int, default=10)
    args = parser.parse_args()

    dataset = PatientDataset(csv_path=args.csv)
    splits: list[dict] = []
    for seed in range(args.seed_start, args.seed_start + args.n_seeds):
        train, test = dataset.split_train_test(
            train_frac=0.7, seed=seed, stratify_by_drug=True, protocol="random"
        )
        splits.append(describe(f"random_seed_{seed}", "random", train, test, seed=seed))

    for drug in sorted({example.drug_name for example in dataset.examples}):
        train, test = dataset.split_train_test(protocol="held_out_drug", held_out_drug=drug)
        splits.append(describe(f"held_out_drug_{drug}", "held_out_drug", train, test, drug=drug))

    cancer_counts = Counter(example.cancer_type for example in dataset.examples)
    for cancer, n_rows in sorted(cancer_counts.items()):
        if n_rows < args.min_cancer_test:
            continue
        train, test = dataset.split_train_test(protocol="held_out_cancer", held_out_cancer=cancer)
        splits.append(
            describe(f"held_out_cancer_{cancer}", "drug_x_cancer_shift", train, test, cancer=cancer)
        )

    source_hash = hashlib.sha256(Path(args.csv).read_bytes()).hexdigest()
    payload = {
        "format": "tier3_split_manifest_v1",
        "source_csv": args.csv,
        "source_sha256": source_hash,
        "cohort_n": len(dataset),
        "splits": splits,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary = pd.DataFrame(
        [
            {
                key: value
                for key, value in split.items()
                if key not in {"train_rows", "test_rows", "test_drugs", "test_cancers"}
            }
            | {
                "test_drugs": json.dumps(split["test_drugs"], sort_keys=True),
                "test_cancers": json.dumps(split["test_cancers"], sort_keys=True),
            }
            for split in splits
        ]
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(f"wrote {len(splits)} leakage-free splits for {len(dataset)} rows to {out_dir}")


if __name__ == "__main__":
    main()
