"""How many of the 386 DeepSADR cell-line drugs get BindingDB pathway evidence, under different IC50 / similarity thresholds?
Run from b2bnet_code: python ../ijcai2027_paper/analysis/evidence_scaleup.py"""
import json, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
out = Path('../ijcai2027_paper/analysis'); gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
b = pd.read_csv('data_real/tier1_binding_quadruplets.csv', usecols=['smiles', 'protein_id', 'ic50_nm'])
b['v'] = pd.to_numeric(b.ic50_nm.astype(str).str.replace('>', '', regex=False).str.replace('<', '', regex=False), errors='coerce')
b = b[b.v.notna()]
pool = json.load(open('data_real/bridge_protein_pool_real.json')); p2p = pool['protein_to_pathways']
b = b[b.protein_id.isin(p2p)].copy()
b['can'] = [Chem.MolToSmiles(m) if (m := Chem.MolFromSmiles(s)) is not None else None for s in b.smiles]
b = b[b.can.notna()]
comp = b.can.drop_duplicates().tolist(); fps = [gen.GetFingerprint(Chem.MolFromSmiles(c)) for c in comp]
drugs = pd.read_csv('deepsadr_repo/data/Cell/drugs_Smiles.csv')
resp = pd.read_csv('deepsadr_repo/data/Cell/DC_response.csv', usecols=['DRUG_NAME'])
n_rows = resp.DRUG_NAME.str.lower().value_counts()
rows = []
for r in drugs.itertuples():
    m = Chem.MolFromSmiles(r.Csmiles)
    if m is None: continue
    sims = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), fps))
    simmap = dict(zip(comp, sims))
    bb = b.assign(sim=b.can.map(simmap))
    for nm in (100, 1000, 1605, 10000):
        for tan in (0.7, 0.8, 0.9):
            s = bb[(bb.v < nm) & (bb.sim >= tan)]
            q = len({k for p in s.protein_id.unique() for k in p2p[p]})
            rows.append((r.Name.lower(), nm, tan, q, s.protein_id.nunique(), int(n_rows.get(r.Name.lower(), 0))))
df = pd.DataFrame(rows, columns=['drug', 'ic50_nm', 'tanimoto', 'q', 'targets', 'response_rows'])
df.to_csv(out/'evidence_scaleup.csv', index=False)
g = df.assign(sup=df.q > 0).groupby(['ic50_nm', 'tanimoto']).agg(supported=('sup', 'sum'), rows=('response_rows', lambda x: int(x[df.loc[x.index, 'sup']].sum())), maxq=('q', 'max'))
print(g)
