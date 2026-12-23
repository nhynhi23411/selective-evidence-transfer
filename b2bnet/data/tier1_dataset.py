"""Tier-1 (BindingDB) dataset: quadruplets of (SMILES, text, HTA, protein)
with optional IC50 class label, per GRAM-DTI Sec 4.1 / de cuong Muc 6.1.

Real use: point `csv_path` at a file with columns
    smiles, text, hta, protein_seq, protein_id, ic50_class
(ic50_class in {0,1,2} for effective/medium/ineffective, or -1/empty if the
pair has no IC50 measurement -- ic50_head.ic50_loss masks those out).
Building that CSV from raw BindingDB + TRIDENT extension files is a Stage-0
data-engineering task (Muc 6.2), out of scope for this module.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional

import torch
from torch.utils.data import Dataset


@dataclass
class Tier1Example:
    smiles: str
    text: str
    hta: str
    protein_seq: str
    protein_id: str
    ic50_class: int  # -1 = no label


class BindingDBQuadrupletDataset(Dataset):
    def __init__(self, csv_path: Optional[str] = None, examples: Optional[List[Tier1Example]] = None,
                 max_rows: Optional[int] = None):
        if examples is not None:
            self.examples = examples
        elif csv_path is not None:
            import pandas as pd

            df = pd.read_csv(csv_path, nrows=max_rows)
            self.examples = [
                Tier1Example(
                    smiles=row["smiles"], text=row.get("text", ""), hta=row.get("hta", ""),
                    protein_seq=row["protein_seq"], protein_id=row.get("protein_id", str(i)),
                    ic50_class=int(row["ic50_class"]) if str(row.get("ic50_class", "")).strip() not in ("", "nan") else -1,
                )
                for i, row in df.iterrows()
            ]
        else:
            raise ValueError("provide either csv_path or examples")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tier1Example:
        return self.examples[idx]


def collate_tier1(batch: List[Tier1Example]):
    return (
        {
            "smiles": [b.smiles for b in batch],
            "text": [b.text for b in batch],
            "hta": [b.hta for b in batch],
            "protein": [b.protein_seq for b in batch],
        },
        torch.tensor([b.ic50_class for b in batch], dtype=torch.long),
    )


_TOY_SMILES = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)CC", "O=C(C)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"]
_TOY_PROTEIN_AA = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWELVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"


def make_synthetic_tier1(n: int = 32, seed: int = 0) -> BindingDBQuadrupletDataset:
    rng = random.Random(seed)
    examples = []
    for i in range(n):
        smiles = rng.choice(_TOY_SMILES)
        protein = _TOY_PROTEIN_AA[: rng.randint(40, len(_TOY_PROTEIN_AA))]
        examples.append(
            Tier1Example(
                smiles=smiles,
                text=f"a small molecule related to compound {i}",
                hta=f"class:organic_compound|subclass:{i % 5}",
                protein_seq=protein,
                protein_id=f"P{i:04d}",
                ic50_class=rng.choice([0, 1, 2, -1]),
            )
        )
    return BindingDBQuadrupletDataset(examples=examples)
