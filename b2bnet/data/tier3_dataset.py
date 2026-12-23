"""Tier-3 (TCGA patient) dataset -- same shape as Tier-2's, de cuong Muc 6.1
("555 mau, 5 thuoc"). Kept as a distinct class (rather than reusing
CellLineDataset) so Tier-2/Tier-3 data-loading logic can diverge later
(e.g. patient-specific covariates, recurrence-time-derived labels)."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional

from torch.utils.data import Dataset


@dataclass
class Tier3Example:
    drug_smiles: str
    gene_expr: Dict[str, float]
    response: float
    drug_name: str = ""
    patient_id: str = ""
    cancer_type: str = ""


class PatientDataset(Dataset):
    def __init__(self, csv_path: Optional[str] = None, examples: Optional[List[Tier3Example]] = None,
                 max_rows: Optional[int] = None):
        if examples is not None:
            self.examples = examples
        elif csv_path is not None:
            import pandas as pd

            df = pd.read_csv(csv_path, nrows=max_rows)
            gene_cols = [c for c in df.columns if c.startswith("gene_")]

            def optional_text(value) -> str:
                return "" if pd.isna(value) else str(value)

            self.examples = [
                Tier3Example(
                    drug_smiles=row["drug_smiles"],
                    gene_expr={c[len("gene_"):]: float(row[c]) for c in gene_cols},
                    response=float(row["response"]),
                    drug_name=optional_text(row.get("drug_name", "")),
                    patient_id=optional_text(row.get("patient_id", row.get("sample_id", ""))),
                    cancer_type=optional_text(row.get("cancer_type", "")),
                )
                for _, row in df.iterrows()
            ]
        else:
            raise ValueError("provide either csv_path or examples")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tier3Example:
        return self.examples[idx]

    def split_train_test(self, train_frac: float = 0.7, seed: int = 0,
                         stratify_by_drug: bool = False, protocol: str = "random",
                         held_out_drug: str | None = None,
                         held_out_cancer: str | None = None):
        if protocol == "held_out_drug":
            if not held_out_drug:
                raise ValueError("held_out_drug protocol requires held_out_drug")
            target = held_out_drug.strip().casefold()
            train = [ex for ex in self.examples if (ex.drug_name or "").strip().casefold() != target]
            test = [ex for ex in self.examples if (ex.drug_name or "").strip().casefold() == target]
            if not train or not test:
                raise ValueError(f"held-out drug {held_out_drug!r} does not produce non-empty train/test sets")
            return PatientDataset(examples=train), PatientDataset(examples=test)
        if protocol == "held_out_cancer":
            if not held_out_cancer:
                raise ValueError("held_out_cancer protocol requires held_out_cancer")
            if not any((ex.cancer_type or "").strip() for ex in self.examples):
                raise ValueError(
                    "held-out cancer requested, but Tier-3 data has no cancer_type annotation"
                )
            target = held_out_cancer.strip().casefold()
            train = [ex for ex in self.examples if (ex.cancer_type or "").strip().casefold() != target]
            test = [ex for ex in self.examples if (ex.cancer_type or "").strip().casefold() == target]
            if not train or not test:
                raise ValueError(f"held-out cancer {held_out_cancer!r} does not produce non-empty train/test sets")
            return PatientDataset(examples=train), PatientDataset(examples=test)
        if protocol != "random":
            raise ValueError(f"unknown split protocol {protocol!r}")
        if stratify_by_drug:
            groups = {}
            for i, ex in enumerate(self.examples):
                key = (ex.drug_name or ex.drug_smiles, int(ex.response))
                groups.setdefault(key, []).append(i)
            rng = random.Random(seed)
            train_idx, test_idx = [], []
            for ids in groups.values():
                rng.shuffle(ids)
                cut = max(1, min(len(ids) - 1, int(round(len(ids) * train_frac)))) if len(ids) > 1 else len(ids)
                train_idx.extend(ids[:cut]); test_idx.extend(ids[cut:])
            rng.shuffle(train_idx); rng.shuffle(test_idx)
            return (PatientDataset(examples=[self.examples[i] for i in train_idx]),
                    PatientDataset(examples=[self.examples[i] for i in test_idx]))
        idx = list(range(len(self.examples)))
        random.Random(seed).shuffle(idx)
        cut = int(len(idx) * train_frac)
        train = PatientDataset(examples=[self.examples[i] for i in idx[:cut]])
        test = PatientDataset(examples=[self.examples[i] for i in idx[cut:]])
        return train, test


_TOY_DRUGS_5 = {  # stand-ins for Fluorouracil, Temozolomide, Sorafenib, Gemcitabine, Cisplatin
    "Fluorouracil": "O=C1NC(=O)C(F)=CN1",
    "Temozolomide": "CN1C(=O)N2C=NC2=NN1C(=O)N",
    "Sorafenib": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
    "Gemcitabine": "Nc1ccn(c(=O)n1)C1OC(CO)C(O)C1(F)F",
    "Cisplatin": "N.N.Cl[Pt]Cl",
}


def make_synthetic_tier3(n: int = 60, num_genes: int = 30, seed: int = 1) -> PatientDataset:
    rng = random.Random(seed)
    gene_ids = [f"GENE{i}" for i in range(num_genes)]
    drugs = list(_TOY_DRUGS_5.values())
    examples = []
    for i in range(n):
        expr = {g: rng.gauss(0, 1) for g in gene_ids}
        examples.append(
            Tier3Example(
                drug_smiles=drugs[i % len(drugs)],
                gene_expr=expr,
                response=float(rng.random() > 0.5),
            )
        )
    return PatientDataset(examples=examples)
