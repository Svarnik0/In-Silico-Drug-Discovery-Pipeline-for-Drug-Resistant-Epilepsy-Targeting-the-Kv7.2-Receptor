#!/usr/bin/env python
"""
E82: the 18 sulfone + thiadiazole-amide compounds of E80, split into parental-cell-active (AID 2282) vs clean. Declared in docs/experiment_log.md BEFORE it is run.
Reads reports/e80_sulfonylpyrimidine_table.csv. Descriptive: prints structures and descriptors, plus a label-permutation test of the best single descriptor.
Usage: python scripts/sulfonyl_series_split.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from sklearn.metrics import roc_auc_score

from common import DIRS

R = DIRS["reports"]
d = pd.read_csv(R / "e80_sulfonylpyrimidine_table.csv")
s = d[(d["x"] == "sulfone") & d["tda"].astype(bool)].copy().reset_index(drop=True)
SUL = Chem.MolFromSmarts("[#6][SX4](=O)(=O)c1ncc(Cl)c(C(=O)N)n1")
TD = Chem.MolFromSmarts("C(=O)[NH]c1nnc([*])s1")


def pieces(smi):
    m = Chem.MolFromSmiles(smi)
    rs = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)
    sa = m.GetSubstructMatch(SUL)
    # heavy atoms of the sulfone R group: atoms on the carbon side of C-S bond
    cs = sa[0]
    sn = sa[1]
    em = Chem.RWMol(m)
    em.RemoveBond(cs, sn)
    frs = Chem.GetMolFrags(em, asMols=False)
    nR = [len(f) for f in frs if cs in f][0]
    # thiadiazole 5-substituent size (0 if unsubstituted)
    tm = m.GetSubstructMatch(Chem.MolFromSmarts("C(=O)[NH]c1nnc(*)s1"))
    nT = 0
    if tm:
        em2 = Chem.RWMol(m)
        em2.RemoveBond(tm[6], tm[7])
        nT = [len(f) for f in Chem.GetMolFrags(em2, asMols=False) if tm[7] in f][0]
    return dict(MW=Descriptors.MolWt(m), logP=Crippen.MolLogP(m), TPSA=rdMolDescriptors.CalcTPSA(m), RotB=rdMolDescriptors.CalcNumRotatableBonds(m), HBD=rdMolDescriptors.CalcNumHBD(m), sulfoneR_atoms=nR, thiadiazole5_atoms=nT)


P = pd.DataFrame([pieces(x) for x in s["smiles"]])
s = pd.concat([s, P], axis=1)
s["par"] = s["a82"].astype(int)
print(f"{len(s)} series compounds: {int(s['par'].sum())} active in parental cells, {int((1 - s['par']).sum())} clean\n")
for _, r in s.sort_values("par").iterrows():
    print(f"  parental={int(r['par'])} 2287active={int(r['a87'])} dev={int(r['in_dev'])} sulfoneR={int(r['sulfoneR_atoms'])} T5={int(r['thiadiazole5_atoms'])} logP={r['logP']:.1f} MW={r['MW']:.0f}  {r['smiles']}")
cols = list(P.columns)
y = s["par"].to_numpy()
obs = {}
for c in cols:
    a = roc_auc_score(y, s[c]) if 0 < y.sum() < len(y) else np.nan
    obs[c] = max(a, 1 - a)
print("\nSingle-descriptor AUC (direction-free) for parental-active vs clean:")
for c in cols:
    print(f"   {c:18s} {obs[c]:.3f}   clean median {s.loc[y == 0, c].median():.1f}  parental median {s.loc[y == 1, c].median():.1f}")
rng = np.random.default_rng(20241117)
best = max(obs.values())
cnt = 0
N = 10000
for _ in range(N):
    yp = rng.permutation(y)
    m = max(max(roc_auc_score(yp, s[c]), 1 - roc_auc_score(yp, s[c])) for c in cols)
    cnt += m >= best
p = (cnt + 1) / (N + 1)
bc = max(obs, key=obs.get)
print(f"\nBest descriptor {bc} AUC {best:.3f}; permutation p of the maximum over {len(cols)} descriptors = {p:.3f}")
print(f"DECLARED READING R5: {'a descriptor separates the two groups' if best >= 0.85 and p < 0.05 else 'no descriptor separates the groups beyond chance (n = 6 vs 12)'}")
s.drop(columns=["mol"], errors="ignore").to_csv(R / "e82_series_split.csv", index=False)
