"""Small shared enum/factory for the Muc 7.1/7.2 node-init ablation variants
(BRIDGE-mean vs BRIDGE-attention, BRIDGE-random control, w/o Tier 1).

The actual per-sample node-feature construction (combining BRIDGE(.) output
with DeepSADR's GSE(sample expression)) lives in pipeline_utils.py, which is
what train_stage2.py/train_stage3.py import -- this file only holds the
`Bridge` factory shared by both.
"""
from __future__ import annotations

from typing import Literal, Optional

from ..modules.bridge import Bridge

NodeInitVariant = Literal[
    "bridge_attention", "bridge_mean", "evidence_gated", "evidence_gated_matched",
    "bridge_random", "from_scratch",
]


def make_bridge(node_dim: int, num_pathways: int, variant: NodeInitVariant) -> Optional[Bridge]:
    if variant in ("bridge_attention", "evidence_gated", "evidence_gated_matched"):
        return Bridge(node_dim, num_pathways, variant="attention")
    if variant == "bridge_mean":
        return Bridge(node_dim, num_pathways, variant="mean")
    return None  # bridge_random / from_scratch don't use a Bridge module at all
