#!/usr/bin/env python
"""
E87 (part A) and E88 (part B): ranking analogues. One script, two analyses, declared in docs/experiment_log.md BEFORE they are run.
 A  Potency ranking from ChEMBL: within each assay, does BAG8 (zero-shot, dev-HTS trained) rank compounds by pEC50, and does a leave-one-DOCUMENT-out potency model (ridge and kNN on ChEMBL pEC50 centred per assay) do better? Reads reports/e74b_cache_*.json written by chembl_sar_inventory.py.
 B  Feature exploration on retigabine-site SAR sets (Liu S_L, Musella S_U, Hernandez retigabine-type S_H, Greifswald inverted-linker S_G): a small set of physics-informed features, tested by univariate stratified permutation with FDR and by leave-one-SOURCE-out logistic regression against BAG8 and B0.
Relative free-energy calculations are NOT included (see the log: not feasible on an 8-core CPU).
Usage: python scripts/analog_ranking_suite.py [--part A|B|AB] [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolDescriptors, rdFingerprintGenerator as G
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
MG = G.GetMorganGenerator(radius=2, fpSize=2048)
EC50_LIKE = ("EC50", "AC50", "POTENCY")
MODELS_A = ["BAG8", "C2", "B0", "NN", "RIDGE", "KNN"]
MIN_GROUP, MIN_RANGE, MIN_GROUPS = 6, 1.0, 8
RIDGE_ALPHA, KNN_K = 10.0, 5


# ------------------------------------------------------------------ shared
def to_uM(v, u):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    f = {"nM": 1e-3, "uM": 1.0, "um": 1.0, "µM": 1.0, "mM": 1e3, "M": 1e6, "pM": 1e-6}.get(u)
    return v * f if f else np.nan


def std_smiles(s):
    try:
        m = standardize(s)
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:
        return None


def build_scorer(R, P_, workers, quick):
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if quick:
        par["iters"] = min(par["iters"], 30)
    sp = pd.read_csv(P_ / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    ydev = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    c2 = fit(X, ydev, par)
    bag = fit_bag(X, ydev, par, n=3 if quick else 8)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), ydev)
    pf = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev.loc[ydev == 1, "smiles_std"]]
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def score(smiles):
        cc, dd = compute_features(list(smiles), workers)
        Xp = matrix(cc, dd, keep)
        return {"BAG8": bag_logit(bag, Xp), "C2": lg(c2.predict_proba(Xp)[:, 1]), "B0": b0.decision_function(scal.transform(props(list(smiles)))),
                "NN": np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), pf)) for s in smiles])}
    return score, set(dev["smiles_std"].dropna())


def mean_boot(vals, n, rng):
    """vals: array (groups x models); returns means and percentile CIs from a bootstrap over groups"""
    vals = np.asarray(vals, float)
    mean = np.nanmean(vals, axis=0)
    idx = rng.integers(0, len(vals), (n, len(vals)))
    boots = np.nanmean(vals[idx], axis=1)
    return mean, np.percentile(boots, [2.5, 97.5], axis=0), boots


# ------------------------------------------------------------------ part A
def load_chembl(R):
    rows = []
    files = sorted(R.glob("e74b_cache_*.json"))
    if not files:
        raise SystemExit("no reports/e74b_cache_*.json: run scripts/chembl_sar_inventory.py first (it writes them)")
    for cf in files:
        rows += json.loads(cf.read_text())
    d = pd.DataFrame(rows)
    d = d[d["standard_type"].fillna("").str.upper().isin(EC50_LIKE) & (d["standard_relation"] == "=")].copy()
    d["uM"] = [to_uM(v, u) for v, u in zip(d["standard_value"], d["standard_units"])]
    d = d[d["uM"] > 0].dropna(subset=["canonical_smiles", "assay_chembl_id", "document_chembl_id", "molecule_chembl_id"])
    d["pEC50"] = 6 - np.log10(d["uM"])
    d = d.groupby(["document_chembl_id", "assay_chembl_id", "molecule_chembl_id"]).agg(smiles=("canonical_smiles", "first"), pEC50=("pEC50", "median")).reset_index()
    d["std"] = [std_smiles(s) for s in d["smiles"]]
    d = d.dropna(subset=["std"])
    d["ik"] = [MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in d["std"]]
    return d


def counts_fp(smiles, n=2048):
    out = np.zeros((len(smiles), n), np.float32)
    for i, s in enumerate(smiles):
        fp = MG.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s))
        out[i] = fp
    return out


def part_a(a, R, P_, scorer, devset, rng):
    d = load_chembl(R)
    print(f"[A] {len(d)} EC50-like (relation '=') compound-assay values, {d['assay_chembl_id'].nunique()} assays, {d['document_chembl_id'].nunique()} documents")
    d["centred"] = d["pEC50"] - d.groupby("assay_chembl_id")["pEC50"].transform("mean")
    d["in_dev"] = d["std"].isin(devset)
    cnt = d.groupby("assay_chembl_id")["molecule_chembl_id"].nunique()
    d = d[d["assay_chembl_id"].map(cnt) >= 3]   # assays usable for training (centring needs >= 3 compounds)
    ev = d[~d["in_dev"]]
    g = ev.groupby("assay_chembl_id").agg(n=("pEC50", "size"), rng=("pEC50", lambda s: s.max() - s.min()), doc=("document_chembl_id", "first")).reset_index()
    g = g[(g["n"] >= MIN_GROUP) & (g["rng"] >= MIN_RANGE)]
    print(f"[A] evaluation groups (assay with >= {MIN_GROUP} non-dev compounds and a pEC50 range >= {MIN_RANGE}): {len(g)} in {g['doc'].nunique()} documents; compounds in dev removed from evaluation: {int(d['in_dev'].sum())}")
    if len(g) == 0:
        print("[A] no evaluation group: nothing to report")
        return
    uniq = sorted(set(ev[ev["assay_chembl_id"].isin(g["assay_chembl_id"])]["std"]))
    S = scorer(uniq)
    sc = {k: dict(zip(uniq, v)) for k, v in S.items()}
    Xtr_all = counts_fp(list(d["std"]))
    d = d.reset_index(drop=True)
    out_rows = []
    for doc, gd in g.groupby("doc"):
        test_cmpd = set(d.loc[d["document_chembl_id"] == doc, "ik"])
        tr = d[(d["document_chembl_id"] != doc) & (~d["ik"].isin(test_cmpd))]
        tr_idx = tr.index.to_numpy()
        Xtr = np.log1p(Xtr_all[tr_idx])
        rid = Ridge(alpha=RIDGE_ALPHA).fit(Xtr, tr["centred"].to_numpy())
        trfp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in tr["std"]]
        for assay in gd["assay_chembl_id"]:
            e = ev[ev["assay_chembl_id"] == assay].drop_duplicates("std")
            y = e["pEC50"].to_numpy()
            sm = list(e["std"])
            Xe = np.log1p(counts_fp(sm))
            r_ridge = rid.predict(Xe)
            knn = []
            maxsim = []
            for s in sm:
                sims = np.array(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), trfp))
                top = np.argsort(-sims)[:KNN_K]
                maxsim.append(sims[top[0]] if len(sims) else 0.0)
                w = sims[top]
                knn.append(float(np.sum(w * tr["centred"].to_numpy()[top]) / w.sum()) if w.sum() > 0.2 else 0.0)
            pred = {"BAG8": np.array([sc["BAG8"][s] for s in sm]), "C2": np.array([sc["C2"][s] for s in sm]), "B0": np.array([sc["B0"][s] for s in sm]),
                    "NN": np.array([sc["NN"][s] for s in sm]), "RIDGE": r_ridge, "KNN": np.array(knn)}
            row = {"assay": assay, "doc": doc, "n": len(y), "range": float(y.max() - y.min()), "median_max_sim_to_training": float(np.median(maxsim))}
            for m in MODELS_A:
                row[m] = float(spearmanr(y, pred[m])[0]) if np.std(pred[m]) > 0 else 0.0
            out_rows.append(row)
    res = pd.DataFrame(out_rows)
    res.to_csv(R / "e87_potency_groups.csv", index=False)
    print("\n[A] per-assay Spearman rho (pEC50 vs score): assay  doc  n  range  medMaxSim | " + " ".join(f"{m:>6s}" for m in MODELS_A))
    for _, r in res.iterrows():
        print(f"   {r['assay']} {r['doc']} {int(r['n']):3d} {r['range']:.1f} {r['median_max_sim_to_training']:.2f} | " + " ".join(f"{r[m]:+.2f}" for m in MODELS_A))
    if len(res) < MIN_GROUPS:
        print(f"\n[A] only {len(res)} evaluation groups (< {MIN_GROUPS}): descriptive, no verdict")
        return
    mean, ci, boots = mean_boot(res[MODELS_A].to_numpy(), a.n_boot, rng)
    print(f"\n[A] equal-weight mean rho over {len(res)} groups (bootstrap over groups)")
    for i, m in enumerate(MODELS_A):
        print(f"   {m:6s} {mean[i]:+.3f} [{ci[0][i]:+.3f}, {ci[1][i]:+.3f}]")
    ix = {m: i for i, m in enumerate(MODELS_A)}
    dd = {}
    for other in ("BAG8", "B0", "KNN"):
        diff = boots[:, ix["RIDGE"]] - boots[:, ix[other]]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        dd[other] = (mean[ix["RIDGE"]] - mean[ix[other]], lo, hi)
        print(f"   RIDGE - {other}: {dd[other][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    a1 = mean[ix["BAG8"]] >= 0.30 and ci[0][ix["BAG8"]] > 0
    a2 = mean[ix["RIDGE"]] >= 0.30 and ci[0][ix["RIDGE"]] > 0 and dd["BAG8"][0] >= 0.10 and dd["BAG8"][1] > 0 and dd["B0"][0] >= 0.05 and dd["KNN"][0] >= 0.05
    print(f"\n[A] PRE-DECLARED READINGS (E87), descriptive; nothing adopted:\n   A1 BAG8 zero-shot ranks potency (mean rho >= 0.30, lower bound > 0): {a1}\n   A2 leave-one-document-out ridge ranks potency and beats BAG8 by >= 0.10 (lower bound > 0), B0 and kNN by >= 0.05 (mean rho >= 0.30, lower > 0): {a2}")


# ------------------------------------------------------------------ part B
PAT_AC = Chem.MolFromSmarts("[#6,#8]C(=O)[NX3;H1]c1ccccc1")
PAT_LINK_TERM = Chem.MolFromSmarts("[NX3,OX2,SX2,CH2;!$(*C=O)][CH2]c")
RETIG_SOURCES = {"S_L": "e77a_liu_compounds.csv", "S_U": "e81_musella_compounds.csv", "S_H": "e75c_hernandez_compounds.csv", "S_G": "e75_compounds.csv"}
RET_CLASS = [Chem.MolFromSmarts(x) for x in ("[#6,#8]C(=O)[NX3;H1]c1ccc([NX3;!$(N-C=O)][CH2]c)cc1", "[#6,#8]C(=O)[NX3;H1]c1ccc([OX2,SX2][CH2]c)cc1", "[#6,#8]C(=O)[NX3;H1]c1ccc([CH2][NX3;H1]c)cc1", "[#6,#8]C(=O)[NX3;H1]c1ccc([$([CH2][CH2]c),$([CH2](c)c)])cc1")]
FEATS = ["linker_N", "linker_N_alkylated", "carbamate", "acyl_atoms", "acyl_branched", "ortho_NH2", "F_central", "F_terminal", "CF3_terminal_para", "CF3_terminal_other", "terminal_pyridyl",
         "q_amide_N", "q_carbonyl_O", "q_linker_atom", "HBD", "clogP", "TPSA", "d_O_to_terminal_ring", "d_amideN_to_linker"]


def ring_of(m, atom_idx):
    for r in m.GetRingInfo().AtomRings():
        if atom_idx in r and all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r):
            return r
    return None


def features(smi):
    m = Chem.MolFromSmiles(smi)
    f = {k: np.nan for k in FEATS}
    f["HBD"], f["clogP"], f["TPSA"] = rdMolDescriptors.CalcNumHBD(m), Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m)
    mh = Chem.AddHs(m)
    AllChem.ComputeGasteigerCharges(m)
    q = lambda i: float(m.GetAtomWithIdx(i).GetProp("_GasteigerCharge"))
    ac = m.GetSubstructMatch(PAT_AC)
    lk = m.GetSubstructMatch(PAT_LINK_TERM)
    f["carbamate"] = int(ac != () and m.GetAtomWithIdx(ac[0]).GetAtomicNum() == 8)
    f["ortho_NH2"] = int(m.HasSubstructMatch(Chem.MolFromSmarts("[NH2]c:c[NH]C(=O)")))
    if ac:
        c_idx, o_idx, n_idx = ac[1], [n.GetIdx() for n in m.GetAtomWithIdx(ac[1]).GetNeighbors() if n.GetAtomicNum() == 8 and m.GetBondBetweenAtoms(ac[1], n.GetIdx()).GetBondTypeAsDouble() == 2][0], ac[3]
        f["q_amide_N"], f["q_carbonyl_O"] = q(n_idx), q(o_idx)
        ring_c = ring_of(m, ac[4])
        f["F_central"] = sum(1 for i in ring_c for nb in m.GetAtomWithIdx(i).GetNeighbors() if nb.GetAtomicNum() == 9) if ring_c else np.nan
        acyl_c = ac[0]
        em = Chem.RWMol(m)
        em.RemoveBond(c_idx, acyl_c)
        f["acyl_atoms"] = [len(fr) for fr in Chem.GetMolFrags(em, asMols=False) if acyl_c in fr][0]
        f["acyl_branched"] = int(m.GetAtomWithIdx(acyl_c).GetDegree() >= 3 or any(nb.GetDegree() >= 4 for nb in m.GetAtomWithIdx(acyl_c).GetNeighbors()))
    else:
        o_idx = n_idx = None
    if lk:
        link, ch2, t_atom = lk[0], lk[1], lk[2]
        la = m.GetAtomWithIdx(link)
        f["linker_N"] = int(la.GetAtomicNum() == 7)
        f["linker_N_alkylated"] = int(la.GetAtomicNum() == 7 and la.GetTotalNumHs() == 0)
        f["q_linker_atom"] = q(link)
        tr = ring_of(m, t_atom)
        if tr:
            nF = nCF3p = nCF3o = 0
            f["terminal_pyridyl"] = int(any(m.GetAtomWithIdx(i).GetAtomicNum() == 7 for i in tr))
            for i in tr:
                for nb in m.GetAtomWithIdx(i).GetNeighbors():
                    if nb.GetIdx() in tr:
                        continue
                    if nb.GetAtomicNum() == 9:
                        nF += 1
                    if nb.GetAtomicNum() == 6 and sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() == 9) == 3:
                        pos = len(Chem.GetShortestPath(m, t_atom, i)) - 1
                        nCF3p += int(pos == 3)
                        nCF3o += int(pos in (1, 2))
            f["F_terminal"], f["CF3_terminal_para"], f["CF3_terminal_other"] = nF, nCF3p, nCF3o
        # 3D: mean over conformers
        if ac:
            try:
                cids = AllChem.EmbedMultipleConfs(mh, 8, randomSeed=2026)
                if len(cids):
                    AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=200)
                    cen = [sum(mh.GetConformer(c).GetAtomPosition(i).x for i in tr) / len(tr) for c in cids] if False else None
                    d1, d2 = [], []
                    for c in cids:
                        conf = mh.GetConformer(c)
                        pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in tr]).mean(axis=0) if tr else None
                        po = np.array(list(conf.GetAtomPosition(o_idx)))
                        d1.append(np.linalg.norm(po - pts) if pts is not None else np.nan)
                        d2.append(np.linalg.norm(np.array(list(conf.GetAtomPosition(n_idx))) - np.array(list(conf.GetAtomPosition(link)))))
                    f["d_O_to_terminal_ring"], f["d_amideN_to_linker"] = float(np.nanmean(d1)), float(np.mean(d2))
            except Exception:
                pass
    return f


def load_ret_sources(R):
    parts = []
    for tag, fn in RETIG_SOURCES.items():
        d = pd.read_csv(R / fn, dtype=str, keep_default_na=False)
        d = d[d["label"].isin(["A", "I"])].copy()
        if tag in ("S_H", "S_G"):   # only retigabine-type topology
            d = d[[any(Chem.MolFromSmiles(s).HasSubstructMatch(p) for p in RET_CLASS) for s in d["smiles"]]]
        d["y"] = (d["label"] == "A").astype(int)
        g = d.groupby("inchikey").agg(smiles=("smiles", "first"), y=("y", "max")).reset_index()
        g["src"] = tag
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def fast_auc(yy, v):
    r = rankdata(v)
    n1 = yy.sum()
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))


def strat_stat(F, y, src, feat):
    """pooled stratified AUC (weighted by n_pos * n_neg) for one feature; sources lacking a class carry no weight"""
    num = den = 0.0
    for s in np.unique(src):
        m = src == s
        v, yy = F.loc[m, feat].to_numpy(float), y[m]
        ok = ~np.isnan(v)
        v, yy = v[ok], yy[ok]
        if yy.sum() == 0 or yy.sum() == len(yy) or np.std(v) == 0:
            continue
        w = yy.sum() * (len(yy) - yy.sum())
        num += w * fast_auc(yy, v)
        den += w
    return num / den if den else np.nan


def part_b(a, R, P_, scorer, rng):
    d = load_ret_sources(R)
    print("\n[B] retigabine-site SAR sources (labelled, unique structures):")
    print(d.groupby("src")["y"].agg(["size", "sum"]).rename(columns={"size": "n", "sum": "actives"}).to_string())
    F = pd.DataFrame([features(s) for s in d["smiles"]])
    F.insert(0, "src", d["src"].values)
    y, src = d["y"].to_numpy(), d["src"].to_numpy()
    # univariate: stratified permutation with BH-FDR over the features
    obs = {f: strat_stat(F, y, src, f) for f in FEATS}
    ps = {}
    nperm = 1000
    for f in FEATS:
        if np.isnan(obs[f]):
            ps[f] = 1.0
            continue
        cnt = 0
        for _ in range(nperm):
            yp = y.copy()
            for s in np.unique(src):
                m = src == s
                yp[m] = rng.permutation(y[m])
            t = strat_stat(F, yp, src, f)
            cnt += abs(t - 0.5) >= abs(obs[f] - 0.5)
        ps[f] = (cnt + 1) / (nperm + 1)
    pv = np.array([ps[f] for f in FEATS])
    o = np.argsort(pv)
    q = np.empty(len(pv))
    prev = 1.0
    for rank, i in zip(range(len(pv), 0, -1), o[::-1]):
        prev = min(prev, pv[i] * len(pv) / rank)
        q[i] = prev
    print("\n[B1] univariate (pooled stratified AUC, 0.5 = none; > 0.5 = higher in actives), permutation p within source, BH-FDR over the features")
    sig = []
    for f, qq in sorted(zip(FEATS, q), key=lambda t: t[1]):
        per = []
        for s in np.unique(src):
            m = src == s
            v, yy = F.loc[m, f].to_numpy(float), y[m]
            ok = ~np.isnan(v)
            per.append(f"{s}:{roc_auc_score(yy[ok], v[ok]):.2f}" if ok.sum() > 3 and 0 < yy[ok].sum() < ok.sum() and np.std(v[ok]) > 0 else f"{s}:-")
        flag = "SIGNAL" if qq < 0.10 else ""
        if qq < 0.10:
            sig.append(f)
        print(f"   {f:22s} pooled {obs[f]:.3f}  p {ps[f]:.3f}  FDR {qq:.3f}   {' '.join(per)}  {flag}")
    # leave-one-source-out logistic regression with features chosen on the training sources only
    S = scorer(list(d["smiles"]))
    Fi = F[FEATS].copy()
    Fi = Fi.fillna(Fi.median())
    oof = np.full(len(d), np.nan)
    rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
    for held in np.unique(src):
        tr, te = src != held, src == held
        trF = F[tr].reset_index(drop=True)
        stat = {f: strat_stat(trF, y[tr], src[tr], f) for f in FEATS}
        top = [f for f, _ in sorted(stat.items(), key=lambda t: -abs((t[1] if not np.isnan(t[1]) else 0.5) - 0.5))[:5]]
        sc_ = StandardScaler().fit(Fi.loc[tr, top])
        clf = LogisticRegression(max_iter=2000, C=0.3, class_weight="balanced").fit(sc_.transform(Fi.loc[tr, top]), y[tr])
        oof[te] = clf.decision_function(sc_.transform(Fi.loc[te, top]))
        print(f"   held-out {held}: features chosen on the other sources: {top}")
    cmp = {"FEATURES": oof, "BAG8": S["BAG8"], "B0": S["B0"]}
    # per-source AUC where both classes exist, plus pooled AUC with within-source ranks
    print("\n[B2] leave-one-source-out: AUC per held-out source (both classes needed) and pooled within-source-rank AUC")
    for k, v in cmp.items():
        per = []
        for s in np.unique(src):
            m = src == s
            per.append(f"{s}:{roc_auc_score(y[m], v[m]):.2f}" if 0 < y[m].sum() < m.sum() else f"{s}:-")
        pr = np.zeros(len(d))
        for s in np.unique(src):
            m = src == s
            pr[m] = rank(v[m])
        print(f"   {k:9s} pooled {roc_auc_score(y, pr):.3f}   {' '.join(per)}")
    boots = {k: [] for k in cmp}
    prs = {}
    for k, v in cmp.items():
        pr = np.zeros(len(d))
        for s in np.unique(src):
            m = src == s
            pr[m] = rank(v[m])
        prs[k] = pr
    for _ in range(a.n_boot):
        ix = rng.integers(0, len(d), len(d))
        if y[ix].sum() in (0, len(ix)):
            continue
        for k in cmp:
            boots[k].append(roc_auc_score(y[ix], prs[k][ix]))
    pt = {k: roc_auc_score(y, prs[k]) for k in cmp}
    ci = {k: np.percentile(boots[k], [2.5, 97.5]) for k in cmp}
    for k in cmp:
        print(f"   {k:9s} pooled {pt[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")
    b1 = pt["FEATURES"] >= 0.70 and ci["FEATURES"][0] > 0.5 and pt["FEATURES"] - pt["BAG8"] >= 0.05 and pt["FEATURES"] - pt["B0"] >= 0.05
    print(f"\n[B] PRE-DECLARED READINGS (E88), descriptive; nothing adopted:\n   B1 any univariate feature with FDR < 0.10: {bool(sig)} {sig}\n   B2 features transfer across sources (pooled leave-one-source-out AUC >= 0.70 with lower bound > 0.5, and >= BAG8 + 0.05 and >= B0 + 0.05): {b1}")
    F.assign(smiles=d["smiles"].values, y=y).to_csv(R / "e88_features.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="AB")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    scorer, devset = build_scorer(R, P_, a.workers, a.quick)
    if "A" in a.part.upper():
        part_a(a, R, P_, scorer, devset, rng)
    if "B" in a.part.upper():
        part_b(a, R, P_, scorer, rng)


if __name__ == "__main__":
    main()
