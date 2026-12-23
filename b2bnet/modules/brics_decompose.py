"""Drug SMILES -> substructure fragments via BRICS (Degen et al., 2008),
DeepSADR Eq. 1, reused for Tang 1's "phan ra o muc manh" extension (Muc 4.2).

Requires rdkit (`pip install rdkit`).
"""
from __future__ import annotations

import re
from typing import List

try:
    from rdkit import Chem
    from rdkit.Chem import BRICS

    _HAS_RDKIT = True
except ImportError:  # pragma: no cover
    _HAS_RDKIT = False

_DUMMY_ATOM_RE = re.compile(r"\[\d*\*\]")


def brics_decompose(smiles: str, min_fragment_size: int = 1) -> List[str]:
    """Return a list of fragment SMILES for one molecule.

    Falls back to returning the whole molecule as a single "fragment" if
    rdkit is unavailable or BRICS finds no breakable bonds (small molecules).
    """
    if not smiles:
        return []
    if not _HAS_RDKIT:
        return [smiles]

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [smiles]

    # RDKit returns a set. Canonical sorting is required because downstream
    # fragment encoders use positional embeddings; raw set iteration changes
    # between Python processes and breaks same-seed reproducibility.
    frag_smiles = sorted(BRICS.BRICSDecompose(mol, minFragmentSize=min_fragment_size, returnMols=False))
    if not frag_smiles:
        return [smiles]

    # BRICS marks attachment points with isotope-labelled dummy atoms like [1*];
    # strip them so the fragment can be re-tokenized/re-encoded as a plain SMILES.
    cleaned = [_DUMMY_ATOM_RE.sub("", f).strip() for f in frag_smiles]
    cleaned = sorted(c for c in cleaned if c)
    return cleaned or [smiles]
