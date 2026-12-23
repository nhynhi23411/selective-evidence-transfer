"""Audit whether BindingDB can support drug-conditioned pathway evidence."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold


THRESHOLDS = (0.7, 0.8, 0.9)


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a small report table without pandas' optional tabulate dependency."""
    if frame.empty:
        return "_No rows._"
    display = frame.copy()
    for column in display.columns:
        display[column] = display[column].map(
            lambda value: "" if pd.isna(value) else (
                f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)
            )
        )
    headers = [str(column) for column in display.columns]
    rows = [[str(value).replace("|", "\\|") for value in row]
            for row in display.itertuples(index=False, name=None)]
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ])


def mol(smiles):
    return Chem.MolFromSmiles(str(smiles)) if pd.notna(smiles) else None


def canonical(value):
    molecule = mol(value)
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def scaffold(molecule):
    if molecule is None:
        return None
    result = MurckoScaffold.GetScaffoldForMol(molecule)
    return Chem.MolToSmiles(result, canonical=True) if result.GetNumAtoms() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="checkpoints/drug_conditioned_evidence_audit")
    parser.add_argument("--tier2_csv", default="data_real/tier2_cell_line.csv",
                        help="Tier-2 response table whose drugs define the audited cohort.")
    parser.add_argument("--include_tier3", action="store_true", default=True)
    parser.add_argument("--no_tier3", dest="include_tier3", action="store_false",
                        help="Audit only the Tier-2 cohort (used for the 80-drug scale-up).")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    binding = pd.read_csv(
        "data_real/tier1_training.csv",
        usecols=["smiles", "protein_id", "ic50_class"],
    )
    tier2 = pd.read_csv(
        args.tier2_csv, usecols=["drug_name", "drug_smiles"]
    ).drop_duplicates()
    if args.include_tier3:
        tier3 = pd.read_csv(
            "data_real/tier3_patient.csv", usecols=["drug_name", "drug_smiles"]
        ).drop_duplicates()
    else:
        tier3 = tier2.iloc[0:0]
    pool = json.loads(Path("data_real/bridge_protein_pool_real.json").read_text(encoding="utf-8"))
    protein_to_pathways = pool["protein_to_pathways"]
    cluster_names = pool["cluster_names"]

    binding["canonical_smiles"] = binding["smiles"].map(canonical)
    binding["pathway_eligible"] = binding["protein_id"].isin(protein_to_pathways)
    pathway_eligible = binding[
        binding["pathway_eligible"] & binding["canonical_smiles"].notna()
    ].copy()
    # A BindingDB row is not necessarily positive evidence: class 2 is
    # ineffective and class -1 has no usable IC50 label.  Use only the
    # effective tertile (<1605 nM) for the conservative conditioned signal.
    eligible = pathway_eligible[pathway_eligible["ic50_class"] == 0].copy()
    unique_compounds = eligible[["canonical_smiles"]].drop_duplicates().reset_index(drop=True)
    unique_compounds["mol"] = unique_compounds["canonical_smiles"].map(mol)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    unique_compounds["fingerprint"] = unique_compounds["mol"].map(generator.GetFingerprint)
    unique_compounds["scaffold"] = unique_compounds["mol"].map(scaffold)

    tier2_map = {canonical(row.drug_smiles): row.drug_name for row in tier2.itertuples()}
    tier3_map = {canonical(row.drug_smiles): row.drug_name for row in tier3.itertuples()}
    response_rows = []
    for canonical_smiles in sorted((set(tier2_map) | set(tier3_map)) - {None}):
        response_rows.append({
            "canonical_smiles": canonical_smiles,
            "drug_name": tier3_map.get(canonical_smiles, tier2_map.get(canonical_smiles)),
            "in_tier2": canonical_smiles in tier2_map,
            "in_tier3": canonical_smiles in tier3_map,
        })
    response = pd.DataFrame(response_rows)

    coverage_rows, threshold_rows, nearest_rows, pathway_rows = [], [], [], []
    conditioned_map = {}
    eligible_canonical = set(eligible["canonical_smiles"])
    eligible_scaffolds = set(unique_compounds["scaffold"].dropna())
    fingerprints = unique_compounds["fingerprint"].tolist()

    for drug in response.itertuples():
        drug_mol = mol(drug.canonical_smiles)
        drug_fp = generator.GetFingerprint(drug_mol)
        drug_scaffold = scaffold(drug_mol)
        similarities = np.asarray(DataStructs.BulkTanimotoSimilarity(drug_fp, fingerprints))
        order = np.argsort(-similarities)
        similarity_by_canonical = dict(zip(unique_compounds["canonical_smiles"], similarities))
        exact_rows = eligible[eligible["canonical_smiles"] == drug.canonical_smiles]
        scaffold_compounds = unique_compounds[
            unique_compounds["scaffold"].eq(drug_scaffold)
        ] if drug_scaffold else unique_compounds.iloc[0:0]
        scaffold_rows = eligible[eligible["canonical_smiles"].isin(scaffold_compounds["canonical_smiles"])]
        coverage_rows.append({
            "drug_name": drug.drug_name,
            "in_tier2": drug.in_tier2,
            "in_tier3": drug.in_tier3,
            "canonical_smiles": drug.canonical_smiles,
            "murcko_scaffold": drug_scaffold,
            "canonical_exact_match": drug.canonical_smiles in eligible_canonical,
            "exact_observations": len(exact_rows),
            "exact_targets": exact_rows["protein_id"].nunique(),
            "scaffold_present": bool(drug_scaffold and drug_scaffold in eligible_scaffolds),
            "scaffold_compounds": scaffold_rows["canonical_smiles"].nunique(),
            "scaffold_observations": len(scaffold_rows),
            "scaffold_targets": scaffold_rows["protein_id"].nunique(),
            "nearest_similarity": float(similarities[order[0]]),
            "nearest_canonical_smiles": unique_compounds.iloc[order[0]]["canonical_smiles"],
        })
        for rank, compound_index in enumerate(order[:10], start=1):
            row = unique_compounds.iloc[compound_index]
            candidate_rows = eligible[eligible["canonical_smiles"] == row["canonical_smiles"]]
            nearest_rows.append({
                "drug_name": drug.drug_name,
                "rank": rank,
                "similarity": float(similarities[compound_index]),
                "candidate_smiles": row["canonical_smiles"],
                "same_scaffold": bool(drug_scaffold and row["scaffold"] == drug_scaffold),
                "observations": len(candidate_rows),
                "targets": candidate_rows["protein_id"].nunique(),
            })

        eligible_with_similarity = eligible.copy()
        eligible_with_similarity["similarity"] = eligible_with_similarity["canonical_smiles"].map(
            similarity_by_canonical
        )
        for threshold in THRESHOLDS:
            selected = eligible_with_similarity[
                eligible_with_similarity["similarity"] >= threshold
            ].copy()
            threshold_rows.append({
                "drug_name": drug.drug_name,
                "threshold": threshold,
                "candidate_compounds": selected["canonical_smiles"].nunique(),
                "observations": len(selected),
                "targets": selected["protein_id"].nunique(),
                "pathways": len({
                    pathway for protein in selected["protein_id"].unique()
                    for pathway in protein_to_pathways.get(protein, [])
                }),
                "max_similarity": float(selected["similarity"].max()) if len(selected) else float("nan"),
                "mean_similarity": float(selected["similarity"].mean()) if len(selected) else float("nan"),
            })
            if threshold == 0.9:
                per_pathway = {}
                for protein_id, protein_data in selected.groupby("protein_id"):
                    protein_similarity = float(protein_data["similarity"].max())
                    for pathway_index in protein_to_pathways.get(protein_id, []):
                        entry = per_pathway.setdefault(str(pathway_index), {
                            "pathway_name": cluster_names[pathway_index],
                            "proteins": [],
                        })
                        entry["proteins"].append({
                            "protein_id": protein_id,
                            "similarity": protein_similarity,
                            "observations": int(len(protein_data)),
                        })
                conditioned_map[drug.canonical_smiles] = {
                    "drug_name": drug.drug_name,
                    "in_tier2": bool(drug.in_tier2),
                    "in_tier3": bool(drug.in_tier3),
                    "similarity_threshold": threshold,
                    "pathways": per_pathway,
                }
            for pathway_index, pathway_name in enumerate(cluster_names):
                pathway_proteins = {
                    protein for protein, pathways in protein_to_pathways.items()
                    if pathway_index in pathways
                }
                pathway_data = selected[selected["protein_id"].isin(pathway_proteins)]
                if pathway_data.empty:
                    continue
                # Similarity-weight each BindingDB observation; retain raw
                # components so later normalization/calibration is explicit.
                weights = pathway_data["similarity"].to_numpy(float)
                affinity = pathway_data["ic50_class"].to_numpy(float)
                pathway_rows.append({
                    "drug_name": drug.drug_name,
                    "threshold": threshold,
                    "pathway_index": pathway_index,
                    "pathway_name": pathway_name,
                    "compound_count": pathway_data["canonical_smiles"].nunique(),
                    "target_count": pathway_data["protein_id"].nunique(),
                    "observation_count": len(pathway_data),
                    "max_similarity": float(pathway_data["similarity"].max()),
                    "mean_similarity": float(pathway_data["similarity"].mean()),
                    "similarity_weighted_support": float(weights.sum()),
                    "similarity_weighted_ic50_class": float(np.average(affinity, weights=weights)),
                    "reliability_score_raw": float(
                        pathway_data["similarity"].max()
                        * math.log1p(pathway_data["protein_id"].nunique())
                        * math.sqrt(pathway_data["canonical_smiles"].nunique())
                    ),
                })

    coverage = pd.DataFrame(coverage_rows)
    # With --no_tier3 the Tier-3 cohort is empty, so the per-drug rows carry no
    # in_tier3 flag; fall back to ordering by name alone.
    if "in_tier3" in coverage.columns:
        coverage = coverage.sort_values(["in_tier3", "drug_name"], ascending=[False, True])
    else:
        coverage = coverage.sort_values("drug_name")
    thresholds = pd.DataFrame(threshold_rows).sort_values(["drug_name", "threshold"])
    nearest = pd.DataFrame(nearest_rows).sort_values(["drug_name", "rank"])
    pathway = pd.DataFrame(pathway_rows).sort_values(["drug_name", "threshold", "pathway_index"])
    coverage.to_csv(output / "drug_coverage.csv", index=False)
    thresholds.to_csv(output / "threshold_coverage.csv", index=False)
    nearest.to_csv(output / "nearest_neighbors.csv", index=False)
    pathway.to_csv(output / "drug_pathway_evidence_feasibility.csv", index=False)
    (output / "drug_conditioned_positive_evidence.json").write_text(
        json.dumps(conditioned_map, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    tier3_coverage = (coverage[coverage["in_tier3"]] if "in_tier3" in coverage.columns
                      else coverage.iloc[0:0])
    lines = [
        "# Drug-conditioned evidence feasibility audit",
        "",
        f"BindingDB rows: {len(binding):,}; canonicalized: {binding['canonical_smiles'].notna().sum():,}.",
        f"All pathway-mapped rows: {len(pathway_eligible):,}; effective IC50 rows used as positive evidence: {len(eligible):,}.",
        f"Positive-evidence proteins: {eligible['protein_id'].nunique():,}; compounds: {eligible['canonical_smiles'].nunique():,}.",
        f"Response drugs: {len(response)}; Tier-3 drugs: {len(tier3_coverage)}.",
        "",
        "## Tier-3 summary",
        "",
        markdown_table(
            tier3_coverage[[
                "drug_name", "canonical_exact_match", "scaffold_present",
                "nearest_similarity", "scaffold_targets",
            ]]
        ),
        "",
        "## Tier-3 threshold coverage",
        "",
        markdown_table(
            thresholds[thresholds["drug_name"].isin(tier3_coverage["drug_name"])]
        ),
        "",
        "The audit is descriptive. Similarity-derived evidence must be tested against drug-shuffled and pathway-shuffled controls before being treated as biological support.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
