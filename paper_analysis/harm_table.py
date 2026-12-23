import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent
s = pd.read_csv(R/'summary.csv')
M = [('static','Static addition'),('concat','Concatenation'),('attention','Cross-attention'),('unnormalized','Learned gate'),('ood_abstention','Support rule'),('provenance','Provenance')]
L = [r'\begin{tabular}{lrrrrrrrr}', r'\toprule', r'& \multicolumn{4}{c}{Held-out-drug} & \multicolumn{4}{c}{Scaffold-disjoint}\\', r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}', r'Method & $H_0$ & $H_{.01}$ & $H_{.02}$ & $H_{.05}$ & $H_0$ & $H_{.01}$ & $H_{.02}$ & $H_{.05}$\\', r'\midrule']
for m, n in M:
    r = []
    for p in ('heldout3', 'scaffold3'):
        x = s[(s.protocol == p) & (s.method == m)].iloc[0]
        r += [int(x['harm_0']), int(x['harm_0.01']), int(x['harm_0.02']), int(x['harm_0.05'])]
    L.append(n + ' & ' + ' & '.join(str(v) for v in r) + r'\\')
L += [r'\bottomrule', r'\end{tabular}']
(R.parent/'tables'/'harm_table.tex').write_text('\n'.join(L), encoding='utf8')
