"""Per-drug pathway coverage q(d), per-fold threshold tau, and admission decision.
Needs b2bnet_code checkpoints (evidence.pt, ood_abstention fold results). Writes tables/coverage_table.tex."""
import json, glob, sys, torch, pandas as pd
from pathlib import Path
B = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / 'b2bnet_code'
ev = torch.load(B/'checkpoints/pretrained_pair_evidence/evidence.pt', weights_only=False)['evidence']
q = {d: int((v['coverage'].reshape(-1, 13)[0] if v['coverage'].numel() == 13 else v['coverage']).sum()) for d, v in ev.items() if v['target_supported']}
print('q(d):', q)
pd_ = pd.read_csv(Path(__file__).resolve().parent/'per_drug.csv')
rows = []
for proto, pat, key in [('Held-out-drug', 'pretrained_pair_cv_repeats/ood_abstention', 'heldout3'),
                        ('Scaffold-disjoint', 'pretrained_pair_scaffold_cv/results/ood_abstention', 'scaffold3')]:
    t = pd_[pd_.protocol == key].pivot_table(index='drug', columns='method', values='utility')
    for f in sorted(glob.glob(str(B/'checkpoints'/pat/'fold_*.results.json'))):
        r = json.load(open(f)); run = r['runs'][0]; tau = run['metrics']['density_abstention_threshold']
        for dname, m in run['metrics']['per_drug'].items():
            if m['evidence_supported']:
                rows.append((proto, r['fold'], dname, q[dname], int(tau), 'admit' if 0 < q[dname] <= tau else 'suppress', t.loc[dname, 'unnormalized']))
df = pd.DataFrame(rows, columns=['protocol', 'fold', 'drug', 'q', 'tau', 'decision', 'u_gate'])
print(df.to_string())
L = [r'\begin{tabular}{llrrrl}', r'\toprule', r'Protocol & Drug & Fold & $q(d)$ & $\tau$ & Decision\\', r'\midrule']
for _, r in df.iterrows():
    L.append(f"{r.protocol} & {r.drug} & {r.fold} & {r.q} & {r.tau} & {r.decision}\\\\")
L += [r'\bottomrule', r'\end{tabular}']
(Path(__file__).resolve().parents[1]/'tables'/'coverage_table.tex').write_text('\n'.join(L), encoding='utf8')
