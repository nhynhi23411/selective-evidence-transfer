"""Paired per-drug comparison of the support rule against the learned gate (same seeds/folds).
Reads analysis/per_drug.csv; writes tables/paired_table.tex and prints leave-one-drug-out stats."""
import pandas as pd, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent
d = pd.read_csv(R/'per_drug.csv')
rows = []
for p, name in [('heldout3', 'Held-out-drug'), ('scaffold3', 'Scaffold-disjoint')]:
    t = d[d.protocol == p].pivot_table(index='drug', columns='method', values='utility')
    for drug, r in t.iterrows():
        rows.append((name, drug, r.unnormalized, r.ood_abstention, r.ood_abstention - r.unnormalized))
    x = t.drop(index='sorafenib')
    print(name, 'excl. sorafenib: mean U gate %.4f rule %.4f; worst gate %.4f rule %.4f; max|diff| %.1e'
          % (x.unnormalized.mean(), x.ood_abstention.mean(), x.unnormalized.min(), x.ood_abstention.min(),
             (x.ood_abstention - x.unnormalized).abs().max()))
L = [r'\begin{tabular}{llrrr}', r'\toprule', r'Protocol & Drug & Gate $U$ & Rule $U$ & Diff.\\', r'\midrule']
for n, dr, a, b, c in rows:
    L.append(f'{n} & {dr} & {a:+.4f} & {b:+.4f} & {c:+.4f}\\\\')
L += [r'\bottomrule', r'\end{tabular}']
(R.parent/'tables'/'paired_table.tex').write_text('\n'.join(L), encoding='utf8')
