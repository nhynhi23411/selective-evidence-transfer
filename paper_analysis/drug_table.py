"""One table: coverage q(d), thresholds, and learned-gate vs support-rule utility per supported drug."""
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent
q = {'dasatinib': 5, 'erlotinib': 6, 'gefitinib': 4, 'pazopanib': 5, 'pemetrexed': 1, 'sorafenib': 9, 'sunitinib': 6, 'tamoxifen': 1}  # from evidence.pt (coverage_decisions.py)
tau = {'heldout3': {'sorafenib': 6}, 'scaffold3': {'sorafenib': 6, 'pazopanib': 6, 'erlotinib': 9}}  # thresholds of the fold in which each drug is tested
d = pd.read_csv(R/'per_drug.csv')
P = {p: d[d.protocol == p].pivot_table(index='drug', columns='method', values='utility') for p in ('heldout3', 'scaffold3')}
L = [r'\begin{tabular}{lrrrrrr}', r'\toprule', r'& & \multicolumn{2}{c}{Held-out-drug} & \multicolumn{2}{c}{Scaffold-disjoint}\\', r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}', r'Drug & $q(d)$ & Gate $U$ & Rule $U$ & Gate $U$ & Rule $U$ & Channel\\', r'\midrule']
for drug in q:
    a, b = P['heldout3'].loc[drug], P['scaffold3'].loc[drug]
    L.append(f"{drug} & {q[drug]} & {a.unnormalized:+.4f} & {a.ood_abstention:+.4f} & {b.unnormalized:+.4f} & {b.ood_abstention:+.4f} & {'off' if q[drug] > 6 else 'on'}\\\\")
L += [r'\bottomrule', r'\end{tabular}']
(R.parent/'tables'/'drug_table.tex').write_text('\n'.join(L), encoding='utf8')
