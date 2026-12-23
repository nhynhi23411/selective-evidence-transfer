"""Exact learned-parameter counts for each fusion control, at the dim/hidden
values actually used in the saved runs (node_dim=hidden_dim=gate_hidden_dim=
fusion_hidden_dim=64, per configs/pretrained_pair_*.yaml). No training; just
instantiates each module and sums parameter counts.
"""
import argparse
import sys
from pathlib import Path


def count(module) -> int:
    return sum(p.numel() for p in module.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, help='Optional LaTeX table output path')
    args = parser.parse_args()
    sys.path.insert(0, str(args.project_root.resolve()))
    from b2bnet.modules.evidence_baselines import EvidenceConcatBridge, EvidenceCrossAttentionBridge
    from b2bnet.modules.evidence_gate import EvidenceGatedBridge
    from b2bnet.modules.isolated_residual import IsolatedEvidenceResidual
    dim, hidden = 64, 64
    concat = EvidenceConcatBridge(dim=dim, hidden=hidden, dropout=0.1)
    attn = EvidenceCrossAttentionBridge(dim=dim, num_heads=4, dropout=0.1)
    gate = EvidenceGatedBridge(
        dim=dim, hidden=hidden, dropout=0.1,
        safe_residual=True, transfer_scale_init=0.0, density_normalization="none",
    )
    iso = IsolatedEvidenceResidual(dim=dim, hidden=hidden, dropout=0.1)

    rows = [
        ("Static addition", 0),
        ("Concatenation", count(concat)),
        ("Cross-attention", count(attn)),
        ("Isolated-residual head", count(iso)),
        ("Gate (OOD abstention / unnormalized gate / provenance / SelectiveNet-style)", count(gate)),
    ]
    for name, n in rows:
        print(f"{name}: {n:,}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        lines = [r'\begin{tabular}{lr}', r'\toprule', r'Fusion module & Parameters\\', r'\midrule']
        for name, n in rows:
            number = f'{n:,}'.replace(',', '{,}')
            lines.append(f'{name} & {number}' + r'\\')
        lines += [r'\bottomrule', r'\end{tabular}']
        args.output.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == "__main__":
    main()
