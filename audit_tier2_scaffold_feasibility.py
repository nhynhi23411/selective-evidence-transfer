"""Audit deterministic scaffold-group CV feasibility for Tier-2 response drugs.

This script is intentionally audit-only: it does not train a model and does not
modify source data. Fold construction uses drug row counts and evidence-support
status, never response labels. Response labels are inspected only after the fold
assignment has been frozen, to determine whether AUC evaluation is feasible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold


EMPTY_SCAFFOLD_KEY = "__EMPTY_MURCKO_ACYCLIC_OR_INORGANIC__"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def molecule_record(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse SMILES: {smiles!r}")
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold.GetNumAtoms() == 0:
        return {
            "canonical_smiles": canonical,
            "exact_scaffold": "",
            "generic_scaffold": "",
            "scaffold_group": EMPTY_SCAFFOLD_KEY,
            "empty_scaffold": True,
        }
    exact = Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
    generic_mol = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    generic = Chem.MolToSmiles(generic_mol, canonical=True, isomericSmiles=False)
    return {
        "canonical_smiles": canonical,
        "exact_scaffold": exact,
        "generic_scaffold": generic,
        "scaffold_group": generic,
        "empty_scaffold": False,
    }


def supported_drug_names(path: Path) -> tuple[set[str], dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    supported, densities = set(), {}
    for value in payload.values():
        name = str(value.get("drug_name", "")).strip().casefold()
        if not name:
            continue
        density = len(value.get("pathways") or {})
        densities[name] = density
        if value.get("in_tier2") and density > 0:
            supported.add(name)
    return supported, densities


def assign_groups(groups: list[dict], n_folds: int) -> list[list[dict]]:
    """Greedy deterministic balancing without looking at response outcomes."""
    folds: list[list[dict]] = [[] for _ in range(n_folds)]
    state = [{"rows": 0, "drugs": 0, "supported": 0} for _ in range(n_folds)]
    ordered = sorted(
        groups,
        key=lambda group: (
            -group["supported_drugs"], -group["rows"], -group["drug_count"],
            group["scaffold_group"],
        ),
    )
    for group in ordered:
        # Supported groups are distributed by supported count first. Remaining
        # groups primarily balance response-row workload. No response label is
        # used in either score.
        if group["supported_drugs"]:
            score = lambda i: (state[i]["supported"], state[i]["rows"], state[i]["drugs"], i)
        else:
            score = lambda i: (state[i]["rows"], state[i]["drugs"], state[i]["supported"], i)
        target = min(range(n_folds), key=score)
        folds[target].append(group)
        state[target]["rows"] += group["rows"]
        state[target]["drugs"] += group["drug_count"]
        state[target]["supported"] += group["supported_drugs"]
    return folds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier2", default="data_real/tier2_cell_line.csv")
    parser.add_argument(
        "--evidence",
        default="checkpoints/drug_conditioned_evidence_audit/drug_conditioned_positive_evidence.json",
    )
    parser.add_argument("--out-dir", default="checkpoints/pretrained_pair_scaffold_cv")
    parser.add_argument("--n-folds", type=int, default=4)
    args = parser.parse_args()

    tier2_path, evidence_path = Path(args.tier2), Path(args.evidence)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(tier2_path, usecols=["drug_name", "drug_smiles", "response"])
    df["drug_name"] = df["drug_name"].str.strip().str.casefold()
    df["response"] = pd.to_numeric(df["response"])
    if not set(df["response"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Tier-2 response must be binary for this audit")

    smiles_counts = df.groupby("drug_name")["drug_smiles"].nunique()
    if (smiles_counts != 1).any():
        raise ValueError(f"drug names with multiple SMILES: {smiles_counts[smiles_counts != 1].to_dict()}")
    supported, densities = supported_drug_names(evidence_path)

    drug_rows: list[dict] = []
    for drug, group in df.groupby("drug_name", sort=True):
        smiles = str(group["drug_smiles"].iloc[0])
        molecule = molecule_record(smiles)
        drug_rows.append(
            {
                "drug_name": drug,
                "drug_smiles": smiles,
                **molecule,
                "response_rows": len(group),
                "positives": int(group["response"].sum()),
                "negatives": int(len(group) - group["response"].sum()),
                "positive_rate": float(group["response"].mean()),
                "evidence_supported": drug in supported,
                "evidence_density": int(densities.get(drug, 0)),
            }
        )
    drugs = pd.DataFrame(drug_rows).sort_values(["scaffold_group", "drug_name"])

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in drugs.to_dict(orient="records"):
        grouped[row["scaffold_group"]].append(row)
    group_rows: list[dict] = []
    for scaffold_group, items in grouped.items():
        group_rows.append(
            {
                "scaffold_group": scaffold_group,
                "drug_count": len(items),
                "rows": sum(item["response_rows"] for item in items),
                "supported_drugs": sum(bool(item["evidence_supported"]) for item in items),
                "drugs": [item["drug_name"] for item in items],
                "empty_scaffold": scaffold_group == EMPTY_SCAFFOLD_KEY,
            }
        )

    folds = assign_groups(group_rows, args.n_folds)
    drug_to_fold = {}
    for fold, groups_in_fold in enumerate(folds):
        for scaffold_group in groups_in_fold:
            for drug in scaffold_group["drugs"]:
                drug_to_fold[drug] = fold
    drugs["fold"] = drugs["drug_name"].map(drug_to_fold).astype(int)

    fold_records = []
    all_groups = set(drugs["scaffold_group"])
    for fold in range(args.n_folds):
        test = drugs[drugs["fold"] == fold]
        train = drugs[drugs["fold"] != fold]
        test_names = set(test["drug_name"])
        row_mask = df["drug_name"].isin(test_names)
        test_responses = df.loc[row_mask, "response"]
        train_groups = set(train["scaffold_group"])
        test_groups = set(test["scaffold_group"])
        overlap = sorted(train_groups & test_groups)
        record = {
            "fold": fold,
            "train_drugs": sorted(set(train["drug_name"])),
            "test_drugs": sorted(test_names),
            "train_scaffold_groups": sorted(train_groups),
            "test_scaffold_groups": sorted(test_groups),
            "scaffold_overlap": overlap,
            "train_rows": int((~row_mask).sum()),
            "test_rows": int(row_mask.sum()),
            "test_positives": int(test_responses.sum()),
            "test_negatives": int(len(test_responses) - test_responses.sum()),
            "test_positive_rate": float(test_responses.mean()),
            "test_supported_drugs": sorted(test.loc[test["evidence_supported"], "drug_name"]),
            "test_unsupported_drugs": sorted(test.loc[~test["evidence_supported"], "drug_name"]),
            "train_supported_drugs": sorted(train.loc[train["evidence_supported"], "drug_name"]),
            "train_evidence_density_min": int(train.loc[train["evidence_supported"], "evidence_density"].min()),
            "train_evidence_density_max": int(train.loc[train["evidence_supported"], "evidence_density"].max()),
            "test_evidence_densities": {
                row.drug_name: int(row.evidence_density)
                for row in test[test["evidence_supported"]].itertuples()
            },
        }
        record["valid"] = bool(
            not overlap
            and record["test_positives"] > 0
            and record["test_negatives"] > 0
            and record["test_supported_drugs"]
            and record["train_supported_drugs"]
        )
        fold_records.append(record)

    # Every drug and scaffold group must appear in one and only one test fold.
    if set(drug_to_fold) != set(drugs["drug_name"]):
        raise RuntimeError("not every Tier-2 drug was assigned")
    assigned_groups = [group["scaffold_group"] for fold in folds for group in fold]
    if len(assigned_groups) != len(set(assigned_groups)) or set(assigned_groups) != all_groups:
        raise RuntimeError("scaffold groups are missing or duplicated across folds")

    drugs.to_csv(out_dir / "scaffold_drug_manifest.csv", index=False)
    manifest = {
        "format": "tier2_scaffold_group_cv_v1",
        "source_tier2": tier2_path.as_posix(),
        "source_tier2_sha256": sha256_file(tier2_path),
        "source_evidence": evidence_path.as_posix(),
        "source_evidence_sha256": sha256_file(evidence_path),
        "rdkit_version": rdBase.rdkitVersion,
        "scaffold_definition": "generic Bemis-Murcko; all empty cores grouped together",
        "assignment_uses_response_labels": False,
        "assignment_algorithm": "deterministic greedy balance by evidence support and response-row count",
        "n_drugs": len(drugs),
        "n_scaffold_groups": len(group_rows),
        "n_empty_scaffold_drugs": int(drugs["empty_scaffold"].sum()),
        "supported_drugs": sorted(supported & set(drugs["drug_name"])),
        "folds": fold_records,
    }
    manifest_path = out_dir / "fold_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_hash = sha256_file(manifest_path)

    multi_groups = sorted(
        [group for group in group_rows if group["drug_count"] > 1],
        key=lambda group: (-group["drug_count"], group["scaffold_group"]),
    )
    lines = [
        "# Tier-2 scaffold-group CV feasibility audit", "",
        "## Decision", "",
    ]
    all_valid = all(record["valid"] for record in fold_records)
    if all_valid:
        lines.append(
            "**PASS.** Four deterministic scaffold-group folds are feasible under the prespecified audit criteria. "
            "Proceed only with the matched zero versus OOD-abstention decision suite first."
        )
    else:
        invalid = [record["fold"] for record in fold_records if not record["valid"]]
        lines.append(
            f"**FAIL.** Candidate folds {invalid} do not satisfy the prespecified feasibility criteria. "
            "Do not launch scaffold-CV training without revising and documenting the protocol."
        )
    lines += [
        "", "## Protocol", "",
        f"- RDKit: `{rdBase.rdkitVersion}`.",
        "- Grouping key: generic Bemis-Murcko scaffold.",
        "- Empty Murcko cores (acyclic/inorganic compounds) are grouped together in one strict empty-core group.",
        "- Fold assignment uses evidence-support status and response-row counts only; response outcomes are not used.",
        f"- Tier-2 drugs: {len(drugs)}; scaffold groups: {len(group_rows)}; supported drugs: {int(drugs['evidence_supported'].sum())}.",
        f"- Empty-core drugs: {int(drugs['empty_scaffold'].sum())}.",
        f"- Fold-manifest SHA-256: `{manifest_hash}`.",
        "", "## Fold summary", "",
        "| Fold | Test rows | Pos/neg | Test drugs | Supported test drugs | Train density range | Overlap | Valid |",
        "|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for record in fold_records:
        density_range = f"{record['train_evidence_density_min']}–{record['train_evidence_density_max']}"
        lines.append(
            f"| {record['fold']} | {record['test_rows']} | {record['test_positives']}/{record['test_negatives']} | "
            f"{', '.join(record['test_drugs'])} | {', '.join(record['test_supported_drugs'])} | "
            f"{density_range} | {len(record['scaffold_overlap'])} | {record['valid']} |"
        )
    lines += ["", "## Shared scaffold groups", ""]
    if multi_groups:
        for group in multi_groups:
            key = group["scaffold_group"]
            display = "EMPTY MURCKO CORE" if key == EMPTY_SCAFFOLD_KEY else f"`{key}`"
            lines.append(
                f"- {display}: {', '.join(group['drugs'])} "
                f"({group['rows']} response rows; {group['supported_drugs']} supported drugs)."
            )
    else:
        lines.append("- No scaffold group contains more than one response drug.")
    lines += [
        "", "## Interpretation boundary", "",
        "- A PASS means the split is executable and leakage-free by the declared scaffold definition; it does not guarantee stable confidence intervals with only 22 drugs.",
        "- Empty-core compounds are deliberately kept in one test fold. They must not be split across folds and described as scaffold-disjoint independently.",
        "- Fold construction is not label-stratified. Class counts above are a post-assignment audit only.",
        "- The first GPU decision experiment must compare only masked-mean zero and train-support OOD abstention on matched seeds.",
        "", "## Generated artifacts", "",
        "- `scaffold_drug_manifest.csv`",
        "- `fold_manifest.json`",
        "- `FEASIBILITY_REPORT.md`",
    ]
    (out_dir / "FEASIBILITY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[: len(lines)]))


if __name__ == "__main__":
    main()
