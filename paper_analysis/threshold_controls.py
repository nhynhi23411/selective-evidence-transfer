"""Per-drug utility (vs independently trained no-evidence model, same seeds) for threshold/random-rejection controls.
Usage: python threshold_controls.py <b2bnet_code>. Writes tables/controls_table.tex."""
import json, glob, sys, numpy as np, pandas as pd
from pathlib import Path
B = Path(sys.argv[1]); T = Path(__file__).resolve().parents[1]/'tables'
P = {'Held-out-drug': B/'checkpoints/pretrained_pair_cv_repeats', 'Scaffold-disjoint': B/'checkpoints/pretrained_pair_scaffold_cv/results'}
def load(root, m):
    out = {}
    for f in sorted(glob.glob(str(root/m/'fold_*.results.json'))):
        for r in json.load(open(f))['runs']:
            for d, v in r['metrics']['per_drug'].items():
                if v['evidence_supported']:
                    if r['train_seed'] in (50, 51, 52):
                        out.setdefault(d, {})[(r['fold'], r['train_seed'])] = (v['auc'], v['mean_gate'])
    return out
names = {'ood_abstention': 'Train-max rule', 'unnormalized': 'Learned gate (no rule)', 'ctrl_fixed3': 'Fixed $\\tau=3$',
         'ctrl_fixed5': 'Fixed $\\tau=5$', 'ctrl_fixed7': 'Fixed $\\tau=7$', 'ctrl_random50': 'Random rejection ($p=.5$)'}
rows = []
for proto, root in P.items():
    z = load(root, 'zero')
    for m in names:
        x = load(root, m)
        u = {d: np.mean([x[d][k][0] - z[d][k][0] for k in x[d] if k in z[d]]) for d in x}
        g = {d: np.mean([v[1] for v in x[d].values()]) for d in x}
        nrun = sum(len(x[d]) for d in x); nrej = sum(sum(1 for v in x[d].values() if v[1] == 0.0) for d in x)
        rej = [f'{nrej}/{nrun} runs'] if nrej else []
        U = np.array(list(u.values()))
        rows.append((proto, names[m], U.mean(), U.min(), int((U < -.01).sum()), ', '.join(rej) if rej else '--'))
        print(proto, m, round(U.mean(), 4), round(U.min(), 4), int((U < -.01).sum()), rej)
order = list(names.values())
by = {(r[0], r[1]): r for r in rows}
L = [r'\begin{tabular}{lrrrrrr}', r'\toprule', r'& \multicolumn{3}{c}{Held-out-drug} & \multicolumn{3}{c}{Scaffold-disjoint}\\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}', r'Rule & Mean $U$ & Worst $U$ & Off & Mean $U$ & Worst $U$ & Off\\', r'\midrule']
for n in order:
    a = by[('Held-out-drug', n)]; b = by[('Scaffold-disjoint', n)]
    off = lambda r: r[5].split()[0] if r[5] != '--' else '0/24'
    L.append(f'{n} & {a[2]:+.4f} & {a[3]:+.4f} & {off(a)} & {b[2]:+.4f} & {b[3]:+.4f} & {off(b)}\\\\')
L += [r'\bottomrule', r'\end{tabular}']
(T/'controls_table.tex').write_text('\n'.join(L), encoding='utf8')
