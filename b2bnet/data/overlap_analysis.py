"""Stage 0 -- data overlap analysis (de cuong Muc 6.2), the single most
important go/no-go check before any model code is trained: how much do the
three data sources (BindingDB / DepMap+TCGA drugs / DeepSADR's 5
fine-tuning drugs) actually overlap, at the drug level and at the
protein/pathway level?

This module implements the *computation*; it takes already-loaded id lists
/ mappings (real BindingDB + DepMap + TCGA metadata is out of scope for this
repo -- see README for expected file formats) and produces the quantitative
report the proposal's Muc 6.2/6.3 calls for.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

try:
    from rdkit import Chem

    _HAS_RDKIT = True
except ImportError:  # pragma: no cover
    _HAS_RDKIT = False


def to_inchikey(smiles: str) -> str:
    """Canonical identity key for drug-level overlap matching (more robust
    than raw SMILES string equality, per Muc 6.2 "SMILES/InChIKey trung khop")."""
    if not _HAS_RDKIT:
        return smiles.strip()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles.strip()
    return Chem.MolToInchiKey(mol)


@dataclass
class OverlapReport:
    target_drugs: List[str]
    drug_level_hits: Dict[str, bool]
    n_drug_hits: int
    protein_pathway_pairs: int
    recommendation: str


def drug_level_overlap(target_drug_smiles: Dict[str, str], bindingdb_smiles: List[str]) -> Dict[str, bool]:
    """target_drug_smiles: {drug_name: smiles} for DeepSADR's 5 fine-tune drugs.
    bindingdb_smiles: all molecule SMILES present in the Tier-1 pretraining pool.
    """
    bindingdb_keys: Set[str] = {to_inchikey(s) for s in bindingdb_smiles}
    return {name: to_inchikey(smi) in bindingdb_keys for name, smi in target_drug_smiles.items()}


def protein_pathway_overlap(target_drug_proteins: Dict[str, List[str]],
                             bindingdb_proteins: Set[str],
                             protein_to_pathways: Dict[str, List[int]],
                             deepsadr_drug_pathways: Dict[str, List[int]]) -> int:
    """Count (drug, protein, pathway) triples usable to train BRIDGE(.), per
    Muc 6.2's third bullet.

    target_drug_proteins: {drug_name: [protein_ids known to bind it]} (from
        BindingDB, restricted to the 5 target drugs' *class* of targets if
        the drug itself isn't in BindingDB -- see Muc 6.3 fallback).
    bindingdb_proteins: all protein ids present in the Tier-1 pretraining pool.
    protein_to_pathways: GO/KEGG annotation, protein_id -> [pathway cluster ids].
    deepsadr_drug_pathways: {drug_name: [pathway cluster ids DeepSADR's ENRICH
        found for that drug's cell-line/patient DEGs]}.
    """
    count = 0
    for drug, proteins in target_drug_proteins.items():
        target_pathways = set(deepsadr_drug_pathways.get(drug, []))
        for pid in proteins:
            if pid not in bindingdb_proteins:
                continue
            for k in protein_to_pathways.get(pid, []):
                if k in target_pathways:
                    count += 1
    return count


def build_report(target_drug_smiles: Dict[str, str], bindingdb_smiles: List[str],
                  target_drug_proteins: Dict[str, List[str]], bindingdb_proteins: Set[str],
                  protein_to_pathways: Dict[str, List[int]], deepsadr_drug_pathways: Dict[str, List[int]],
                  min_pairs_for_direct_bridge: int = 200) -> OverlapReport:
    drug_hits = drug_level_overlap(target_drug_smiles, bindingdb_smiles)
    n_hits = sum(drug_hits.values())
    n_pairs = protein_pathway_overlap(target_drug_proteins, bindingdb_proteins, protein_to_pathways, deepsadr_drug_pathways)

    if n_pairs >= min_pairs_for_direct_bridge:
        rec = (
            f"GO: {n_pairs} cap (drug, protein, pathway) kha dung -- du de train BRIDGE(.) truc tiep "
            f"o muc pathway (Muc 4.3)."
        )
    elif n_pairs > 0:
        rec = (
            f"CAUTION: chi {n_pairs} cap (< nguong {min_pairs_for_direct_bridge}) -- chuyen sang kich ban "
            f"du phong overlap gian tiep o muc pathway (Muc 6.3) truoc khi dau tu tiep."
        )
    else:
        rec = "NO-GO: khong tim thay overlap protein/pathway nao -- can xem lai nguon du lieu truoc khi code."

    return OverlapReport(
        target_drugs=list(target_drug_smiles.keys()),
        drug_level_hits=drug_hits,
        n_drug_hits=n_hits,
        protein_pathway_pairs=n_pairs,
        recommendation=rec,
    )


def print_report(report: OverlapReport) -> None:
    print("=== Stage 0: Data overlap report (Muc 6.2) ===")
    print(f"Drug-level overlap: {report.n_drug_hits}/{len(report.target_drugs)} target drugs found in BindingDB")
    for name, hit in report.drug_level_hits.items():
        print(f"  - {name}: {'FOUND' if hit else 'not found'}")
    print(f"Protein/pathway-level usable pairs for BRIDGE(.): {report.protein_pathway_pairs}")
    print(report.recommendation)
