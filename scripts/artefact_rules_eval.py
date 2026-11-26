#!/usr/bin/env python
"""
E84a: what separates confirmed clean KCNQ2 openers (P) from parental-cell artefacts (H_art) among the compounds retested in AID 2287/2282, and do pre-declared mechanism rules or a properties-only model help?
Declared in docs/experiment_log.md BEFORE it is run. Input: reports/e78_pubchem_groups.csv (group, smiles). No model trained on dev; dev compounds are NOT removed (nothing here uses the dev-trained models).
Also writes reports/e84_retested_for_upload.csv (P and H_art with an id) for the external frequent-hitter services (E84b).
Usage: python scripts/artefact_rules_eval.py [--n-boot 5000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors, rdFingerprintGenerator as G
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.ML.Cluster import Butina
from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
SEED = 20241117
# rules fixed in the log before the run: (name, mechanism, SMARTS)
RULES = [
    ("coumarin", "fluorophore", "O=c1ccc2ccccc2o1"),
    ("acridine_acridone", "fluorophore", "[$(c1ccc2nc3ccccc3cc2c1),$(O=c1c2ccccc2[nH]c2ccccc12)]"),
    ("xanthene_xanthone", "fluorophore", "[$(c1ccc2c(c1)[#6]c1ccccc1[O,S]2),$(O=c1c2ccccc2oc2ccccc12)]"),
    ("naphthalimide", "fluorophore", "O=C1NC(=O)c2cccc3cccc1c23"),
    ("stilbene_styryl", "fluorophore", "c[CX3]=[CX3]c"),
    ("azo", "quencher", "c/N=N/c"),
    ("azo_any", "quencher", "cN=Nc"),
    ("anthraquinone", "quencher", "O=C1c2ccccc2C(=O)c2ccccc12"),
    ("polyether", "ionophore", "OCCOCCO"),
    ("hydroxyquinoline_8", "chelator", "Oc1cccc2cccnc12"),
    ("catechol", "chelator/redox", "c(O)c[OH]"),
    ("long_alkyl", "surfactant", "[CH2][CH2][CH2][CH2][CH2][CH2][CH2][CH2]"),
    ("heteroaryl_sulfone_2pos", "thiol-reactive", "[#6][SX4](=O)(=O)c1n[c,n][c,n][c,n]n1"),
    ("heteroaryl_sulfone_any", "thiol-reactive", "[#6][SX4](=O)(=O)c(:n)"),
    ("michael_enone", "thiol-reactive", "[CX3]=[CX3][CX3](=O)[#6,#7,#8]"),
    ("quinone", "thiol-reactive/redox", "O=C1C=CC(=O)C=C1"),
    ("alpha_halo_carbonyl", "thiol-reactive", "[CX4]([Cl,Br,I])[CX3]=O"),
    ("isothiocyanate", "thiol-reactive", "N=C=S"),
    ("maleimide", "thiol-reactive", "O=C1C=CC(=O)N1"),
]
BASIC = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=[O,S,N]);!$(N-a);!$(N-[SX4]);!$(N#*);!$(N=*);!$(N-N);!$(N-O)]")
PARAMS = FilterCatalogParams()
PARAMS.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
PAINS = FilterCatalog(PARAMS)
PB = FilterCatalogParams()
PB.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
BRENK = FilterCatalog(PB)


def feats(m):
    ar = rdMolDescriptors.CalcNumAromaticRings(m)
    sp2 = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1 and a.GetHybridization() in (Chem.HybridizationType.SP2, Chem.HybridizationType.SP) and a.GetIsAromatic() or (a.GetAtomicNum() > 1 and a.GetHybridization() == Chem.HybridizationType.SP2))
    ha = m.GetNumHeavyAtoms()
    return dict(MW=Descriptors.MolWt(m), logP=Crippen.MolLogP(m), TPSA=rdMolDescriptors.CalcTPSA(m), HBD=rdMolDescriptors.CalcNumHBD(m), HBA=rdMolDescriptors.CalcNumHBA(m), RotB=rdMolDescriptors.CalcNumRotatableBonds(m),
                AromRings=ar, Fsp3=rdMolDescriptors.CalcFractionCSP3(m), Charge=sum(a.GetFormalCharge() for a in m.GetAtoms()), BasicN=int(m.HasSubstructMatch(BASIC)), HeavyAtoms=ha, Sp2Frac=sp2 / max(ha, 1),
                Halogens=sum(1 for a in m.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53)), MR=Crippen.MolMR(m))


def butina_labels(mols, thr=0.5):
    fp = G.GetMorganGenerator(radius=2, fpSize=2048)
    f = [fp.GetFingerprint(m) for m in mols]
    d = [1 - x for i in range(1, len(f)) for x in DataStructs.BulkTanimotoSimilarity(f[i], f[:i])]
    lab = np.zeros(len(f), int)
    for k, c in enumerate(Butina.ClusterData(d, len(f), thr, isDistData=True)):
        lab[list(c)] = k
    return lab


def auc(y, s):
    return float(roc_auc_score(y, s))


def cl_boot(y, s, lab, n, rng):
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    out = []
    for _ in range(n):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        if 0 < y[ix].sum() < len(ix):
            out.append(roc_auc_score(y[ix], s[ix]))
    return np.percentile(out, [2.5, 97.5])


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    m = len(p)
    prev = 1.0
    for rank, i in zip(range(m, 0, -1), o[::-1]):
        prev = min(prev, p[i] * m / rank)
        q[i] = prev
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    g = pd.read_csv(R / "e78_pubchem_groups.csv")
    g = g[g["group"].isin(["P", "H_art"])].copy()
    ms = [standardize(s) for s in g["smiles"]]
    g["m"] = ms
    g = g[[m is not None for m in ms]].copy()
    g["smi"] = [Chem.MolToSmiles(m) for m in g["m"]]
    g = g.drop_duplicates(["group", "smi"]).reset_index(drop=True)
    g["id"] = ["E84_%05d" % i for i in range(len(g))]
    g[["id", "group", "smi"]].to_csv(R / "e84_retested_for_upload.csv", index=False)
    y = (g["group"] == "H_art").astype(int).to_numpy()   # 1 = artefact
    print(f"P {int((1 - y).sum())}, H_art {int(y.sum())} (unique standardised structures; dev compounds kept)")
    rng = np.random.default_rng(SEED)
    lab = butina_labels(list(g["m"]))
    print(f"Butina-0.50 clusters: {len(np.unique(lab))}")

    # ---- rules (declared a priori)
    rows = []
    flags = {}
    for name, mech, sm in RULES:
        p = Chem.MolFromSmarts(sm)
        assert p is not None, name
        f = np.array([m.HasSubstructMatch(p) for m in g["m"]])
        flags[name] = f
        rows.append((name, mech, f))
    flags["PAINS"] = np.array([PAINS.HasMatch(m) for m in g["m"]])
    flags["Brenk"] = np.array([BRENK.HasMatch(m) for m in g["m"]])
    flags["cationic_amphiphilic"] = np.array([(m.HasSubstructMatch(BASIC) and Crippen.MolLogP(m) >= 3.5) for m in g["m"]])
    mech = {n: m_ for n, m_, _ in RULES}
    mech.update({"PAINS": "generic", "Brenk": "generic", "cationic_amphiphilic": "ionophore/membrane"})
    out = []
    for n, f in flags.items():
        a_, b_ = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
        na, nb = int((y == 1).sum()), int((y == 0).sum())
        if a_ + b_ == 0:
            out.append((n, mech[n], 0, 0, np.nan, 1.0))
            continue
        orr, p = fisher_exact([[a_, na - a_], [b_, nb - b_]])
        out.append((n, mech[n], a_, b_, orr, p))
    q = bh([o[5] for o in out])
    print("\n== Mechanism rules (declared in advance): flagged share of artefacts vs clean openers; Fisher, BH-FDR over all rules")
    useful = []
    for (n, m_, a_, b_, orr, p), qq in zip(out, q):
        fa, fb = a_ / max(1, int(y.sum())), b_ / max(1, int((1 - y).sum()))
        ok = fa >= 0.10 and fb <= 0.03 and qq < 0.05
        if ok:
            useful.append(n)
        print(f"   {n:26s} {m_:20s} artefacts {a_:4d} ({100 * fa:4.1f} %)  clean {b_:4d} ({100 * fb:4.1f} %)  OR {orr:6.2f}  FDR {qq:.3f}  {'USEFUL' if ok else ''}")
    print(f"   rules meeting the declared bar (>= 10 % of artefacts, <= 3 % of clean, FDR < 0.05): {useful or 'none'}")

    # ---- descriptor comparison (exploratory)
    F = pd.DataFrame([feats(m) for m in g["m"]])
    print("\n== Descriptors, direction-free AUC artefact vs clean (exploratory; medians) ==")
    res = []
    for c in F.columns:
        v = F[c].to_numpy(float)
        a_ = auc(y, v)
        res.append((c, max(a_, 1 - a_), np.median(v[y == 1]), np.median(v[y == 0])))
    for c, aa, ma, mb in sorted(res, key=lambda r: -r[1]):
        print(f"   {c:11s} AUC {aa:.3f}   artefact median {ma:.2f}   clean median {mb:.2f}")

    # ---- properties-only model, cluster-grouped CV
    X = StandardScaler().fit_transform(F.to_numpy(float))
    oof = np.zeros(len(g))
    reps = 5
    for r in range(reps):
        perm = np.random.default_rng(SEED + r).permutation(np.unique(lab))
        gmap = {c: i % 5 for i, c in enumerate(perm)}
        fold = np.array([gmap[c] for c in lab])
        for k in range(5):
            tr, te = fold != k, fold == k
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.3).fit(X[tr], y[tr])
            oof[te] += clf.decision_function(X[te]) / reps
    A = auc(y, oof)
    lo, hi = cl_boot(y, oof, lab, a.n_boot, rng)
    print(f"\n== Properties-only logistic model (13 descriptors, C = 0.3, cluster-grouped 5-fold x {reps}): AUC {A:.3f} [{lo:.3f}, {hi:.3f}]  (E79 structure model on the same question: 0.514)")
    # ---- stack: any useful rule flags -> veto; combined with model score
    anyflag = np.zeros(len(g), bool)
    for n in useful:
        anyflag |= flags[n]
    s2 = oof + 5 * anyflag
    A2 = auc(y, s2)
    lo2, hi2 = cl_boot(y, s2, lab, a.n_boot, rng)
    print(f"   stack (model score, rules in 'useful' list force flag): AUC {A2:.3f} [{lo2:.3f}, {hi2:.3f}]  rules used: {useful or 'none'}")
    # operating point: keep >= 90 % of clean openers
    thr = np.percentile(s2[y == 0], 90)
    kept_clean = float((s2[y == 0] <= thr).mean())
    removed_art = float((s2[y == 1] > thr).mean())
    base_art = float(y.mean())
    after = (y == 1)[s2 <= thr].mean()
    print(f"   operating point keeping {100 * kept_clean:.0f} % of clean openers removes {100 * removed_art:.0f} % of artefacts; artefact share among retained retested hits {100 * base_art:.0f} % -> {100 * after:.0f} %")
    r6 = len(useful) > 0
    r7 = A >= 0.65 and lo > 0.5
    r8 = removed_art >= 0.20 and (A2 >= 0.65 and lo2 > 0.5)
    print(f"\n== PRE-DECLARED READINGS (E84a), descriptive; nothing adopted ==\n   R6 at least one mechanism rule meets the bar: {r6}\n   R7 properties-only model AUC >= 0.65 with lower bound > 0.5: {r7}\n   R8 stack removes >= 20 % of artefacts at 90 % clean-opener retention with AUC >= 0.65 [lower > 0.5]: {r8}")
    F.assign(group=g["group"], id=g["id"], oof=oof, stack=s2).to_csv(R / "e84a_scores.csv", index=False)


if __name__ == "__main__":
    main()
