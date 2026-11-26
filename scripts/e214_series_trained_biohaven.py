#!/usr/bin/env python
"""
E214 (declared in docs/experiment_log.md BEFORE it is run): WITHIN-SERIES MODELS TRAINED ON THE LABELLED BIOHAVEN SERIES. Nothing here touches the production models; no gate moves.
Data: the Biohaven extractions E187 (WO2023133256), E192 (WO2023164537), E201 (WO2023164536), E202 (WO2023164538) and E208 (US12351559), labels A / G / I by the one Biohaven symbol rule (++ and +++ = A, + = G, +/- and - = I), flat-structure dedup (InChIKey first block) across sets; flat structures that occur more than once (mostly stereoisomers of one flat structure, within or across sets) with DIFFERENT labels cannot be learned from flat features and are DROPPED, their number is reported (a label-noise indicator); repeats with the same label are kept once. Knopp US9481653 is NOT used (E209: same measurements as E208).
Arms (all trained only on the training folds): SIM (mean of the 3 highest Tanimoto similarities to training A compounds; baseline), PROP (ridge, 8 properties, ordinal target; baseline), RIDGE_ORD (ridge alpha 10 on log1p Morgan counts, target I=0,G=1,A=2), RIDGE_BIN (logistic C=0.05, A vs not A), PROPSTRUCT (E94 recipe: property ridge alpha 1, then ridge alpha 10 on counts for the residual), SVR_ORD (support vector regression, Tanimoto kernel on 2,048-bit Morgan fingerprints, C=1, epsilon 0.1, ordinal target), RF_ORD (random forest regressor, 300 trees, min leaf 2, ordinal target), PAIR (logistic C=0.05, no intercept, on count differences of 20,000 random training pairs with different labels).
Splits (3 repeats each, seeds 214-216): RANDOM (stratified 5-fold, new analogues of known series), G35 (5-fold with whole Butina clusters, cluster = similarity >= 0.65 to the centroid; PRIMARY), G60 (5-fold with coarse clusters, similarity >= 0.40; chemotype-region hold-out).
Metrics on pooled out-of-fold scores (averaged over repeats): AUC A vs I computed INSIDE each set and averaged with weight n_A x n_I (primary; the plain pooled AUC is also printed but is confounded by the different share of A and I in each set),  AUC A vs not-A, Spearman with the ordinal label; per set (E187, E192, E201, E208) for the primary split; 95 % interval by bootstrap over the coarse (G60) clusters, 1,000 resamples (primary split, A vs I).
Declared reading (primary split G35, A vs I): the best of the five learned arms (RIDGE_ORD, RIDGE_BIN, PROPSTRUCT, SVR_ORD, RF_ORD, PAIR; six, so a pass is a LEAD needing replication, not a result) shows SIGNAL if AUC >= 0.70 with lower bound > 0.50 AND exceeds the better of the baselines SIM and PROP by >= 0.05; WEAK if its AUC is 0.60-0.70 or the lower bound <= 0.50; NONE if < 0.60. Also reported without a gate: ORDINAL vs BINARY (RIDGE_ORD - RIDGE_BIN), PAIR - RIDGE_ORD, RANDOM vs G35.
Caveats (declared): labels are symbol bins (A/G/I are coarse and noisy near the boundaries); one company's assay; chemotypes are Biohaven's own (a result here is about expanding within a known series, not about new chemotypes); the five sets share chemistry in part (the cluster splits control this, the RANDOM split does not).
Replication: E208 (127 unique) is reported separately from the pooled result; a lead must also show on E208 alone (OOF A vs I >= 0.60).
Refuses to run twice (reports\\e214_result.json) without --force-rescore.
Usage: python scripts\\e214_series_trained_biohaven.py --workers 8
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props

RDLogger.DisableLog("rdApp.*")
SETS = [("E187", "e187_biohaven_wo2023133256_rows.csv"), ("E192", "e192_biohaven_wo2023164537_rows.csv"), ("E201", "e201_biohaven_wo2023164536_rows.csv"),
        ("E202", "e202_biohaven_wo2023164538_rows.csv"), ("E208", "e208_biohaven_us12351559_rows.csv")]
ORD = {"I": 0, "G": 1, "A": 2}
ARMS = ["SIM", "PROP", "RIDGE_ORD", "RIDGE_BIN", "PROPSTRUCT", "SVR_ORD", "RF_ORD", "PAIR"]
LEARNED = ["RIDGE_ORD", "RIDGE_BIN", "PROPSTRUCT", "SVR_ORD", "RF_ORD", "PAIR"]


def butina_sim(fps, thr):
    n = len(fps)
    sims = [np.array(DataStructs.BulkTanimotoSimilarity(f_, fps)) for f_ in fps]
    nb = [set(np.where(s >= thr)[0]) for s in sims]
    lab = -np.ones(n, int)
    order = np.argsort([-len(x) for x in nb], kind="stable")
    c = 0
    for i in order:
        if lab[i] >= 0:
            continue
        mem = [j for j in nb[i] if lab[j] < 0]
        for j in mem:
            lab[j] = c
        c += 1
    return lab


def folds_random(y, seed, k=5):
    r = np.random.default_rng(seed)
    f = np.zeros(len(y), int)
    for cl in np.unique(y):
        ix = r.permutation(np.where(y == cl)[0])
        f[ix] = np.arange(len(ix)) % k
    return f


def folds_group(grp, y, seed, k=5):
    r = np.random.default_rng(seed)
    ug = np.unique(grp)
    sizes = {g_: (grp == g_).sum() for g_ in ug}
    order = sorted(ug, key=lambda g_: (-sizes[g_], r.random()))
    load = np.zeros(k)
    fa = {}
    for g_ in order:
        j = int(np.argmin(load + r.random(k) * 1e-6))
        fa[g_] = j
        load[j] += sizes[g_]
    return np.array([fa[g_] for g_ in grp])


def tani_kernel(A, B):
    inter = A @ B.T
    na, nb = A.sum(1)[:, None], B.sum(1)[None, :]
    return inter / np.maximum(na + nb - inter, 1)


def fit_predict(tr, te, C, B, Pz, ordy, wk, rs):
    """C counts (log1p), B bits, Pz standardised properties; returns dict arm -> scores for te"""
    out = {}
    ya = ordy[tr]
    Kte = tani_kernel(B[te], B[tr[ya == 2]])
    out["SIM"] = np.sort(Kte, axis=1)[:, -3:].mean(axis=1)
    pm = Ridge(alpha=1.0).fit(Pz[tr], ya)
    out["PROP"] = pm.predict(Pz[te])
    out["RIDGE_ORD"] = Ridge(alpha=10.0).fit(C[tr], ya).predict(C[te])
    out["RIDGE_BIN"] = LogisticRegression(C=0.05, max_iter=2000).fit(C[tr], (ya == 2).astype(int)).decision_function(C[te])
    res = ya - pm.predict(Pz[tr])
    out["PROPSTRUCT"] = pm.predict(Pz[te]) + Ridge(alpha=10.0).fit(C[tr], res).predict(C[te])
    Kall = tani_kernel(B[tr], B[tr])
    out["SVR_ORD"] = SVR(kernel="precomputed", C=1.0, epsilon=0.1).fit(Kall, ya).predict(tani_kernel(B[te], B[tr]))
    out["RF_ORD"] = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=wk, random_state=rs).fit(C[tr], ya).predict(C[te])
    r = np.random.default_rng(rs)
    i1 = r.integers(0, len(tr), 60000)
    i2 = r.integers(0, len(tr), 60000)
    keep = ya[i1] != ya[i2]
    i1, i2 = i1[keep][:20000], i2[keep][:20000]
    sgn = r.random(len(i1)) < 0.5
    D = C[tr][i1] - C[tr][i2]
    yy = (ya[i1] > ya[i2]).astype(int)
    D[sgn], yy[sgn] = -D[sgn], 1 - yy[sgn]
    pl = LogisticRegression(C=0.05, fit_intercept=False, max_iter=2000).fit(D, yy)
    out["PAIR"] = C[te] @ pl.coef_[0]
    return out


def auc2(s, lab, pos, neg, ix=None):
    ix = np.arange(len(s)) if ix is None else ix
    p, n = ix[np.isin(lab[ix], pos)], ix[np.isin(lab[ix], neg)]
    if len(p) < 5 or len(n) < 5:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[s[p], s[n]]))


def strat_auc(s, lab, sets, ix=None, pos=("A",), neg=("I",)):
    """AUC A vs I computed inside each set and averaged with weight n_pos * n_neg (removes between-set differences in the share of A and I)"""
    ix = np.arange(len(s)) if ix is None else ix
    num = den = 0.0
    for st in np.unique(sets[ix]):
        jx = ix[sets[ix] == st]
        p, n = jx[np.isin(lab[jx], pos)], jx[np.isin(lab[jx], neg)]
        if len(p) < 5 or len(n) < 5:
            continue
        w = len(p) * len(n)
        num += w * roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[s[p], s[n]])
        den += w
    return float(num / den) if den else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    if (R / "e214_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e214_result.json exists: E214 already ran (--force-rescore needs a logged reason)")
    rows, seen, dup = [], {}, 0
    for nm, fn in SETS:
        p = next((d / fn for d in (R, P, R.parent / "data", R.parent) if (d / fn).exists()), None)
        if p is None:
            raise SystemExit(f"{fn} not found in reports\\ or processed\\")
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        for lab, s_ in zip(df["label"], df["smiles"]):
            m_ = standardize(s_)
            if m_ is None or lab not in ORD:
                continue
            k_ = MolToInchiKey(m_)[:14]
            if k_ in seen:
                dup += 1
                seen[k_][1].add(lab)
                continue
            seen[k_] = (len(rows), {lab})
            rows.append((nm, Chem.MolToSmiles(m_), lab, k_))
    conf_keys = {k_ for k_, (i_, ls_) in seen.items() if len(ls_) > 1}
    conflicts = len(conf_keys)
    d0 = pd.DataFrame([r_[:3] for r_ in rows if r_[3] not in conf_keys], columns=["set", "smiles", "label"])
    print(f"flat-structure repeats {dup}; flat structures with conflicting labels (mostly stereoisomers, dropped) {conflicts}; kept unique compounds {len(d0)}; per set {d0['set'].value_counts().to_dict()}; labels {d0['label'].value_counts().to_dict()}", flush=True)
    smis = list(d0["smiles"])
    lab = d0["label"].to_numpy()
    sets_arr = d0["set"].to_numpy()
    ordy = np.array([ORD[x] for x in lab])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [Chem.MolFromSmiles(s_) for s_ in smis]
    fps = [gen.GetFingerprint(m_) for m_ in mols]
    B = np.array([list(f_) for f_ in fps], dtype=np.float32)
    C = np.log1p(np.array([gen.GetCountFingerprintAsNumPy(m_) for m_ in mols], dtype=np.float32))
    Pz = StandardScaler().fit_transform(props(smis))
    g35 = butina_sim(fps, 0.65)
    g60 = butina_sim(fps, 0.40)
    print(f"clusters: G35 {len(np.unique(g35))}, G60 {len(np.unique(g60))}", flush=True)
    splits = {"RANDOM": lambda sd: folds_random(ordy, sd), "G35": lambda sd: folds_group(g35, ordy, sd), "G60": lambda sd: folds_group(g60, ordy, sd)}
    oof = {sp: {ar: np.zeros((a.repeats, len(smis))) for ar in ARMS} for sp in splits}
    for sp, ff in splits.items():
        for rep in range(a.repeats):
            fold = ff(214 + rep)
            for k in range(5):
                te = np.where(fold == k)[0]
                tr = np.where(fold != k)[0]
                if len(te) == 0 or (ordy[tr] == 2).sum() < 5:
                    continue
                o = fit_predict(tr, te, C, B, Pz, ordy, a.workers, 214 + rep)
                for ar in ARMS:
                    oof[sp][ar][rep, te] = o[ar]
            print(f"  {sp} repeat {rep} done", flush=True)
    res = dict(n=len(smis), labels=d0["label"].value_counts().to_dict(), dup=dup, label_conflicts=conflicts, clusters=dict(G35=int(len(np.unique(g35))), G60=int(len(np.unique(g60)))))
    rng_ = np.random.default_rng(214)
    ug = np.unique(g60)
    byg = {g_: np.where(g60 == g_)[0] for g_ in ug}
    table = {}
    for sp in splits:
        print(f"\n=== split {sp}: pooled out-of-fold, mean over {a.repeats} repeats ===")
        print(f"{'arm':11s} AUC A-vs-I (within-set, weighted)  AUC A-vs-rest (pooled)  Spearman(ord, pooled)")
        for ar in ARMS:
            ai = np.mean([strat_auc(oof[sp][ar][r_], lab, sets_arr) for r_ in range(a.repeats)])
            ap_ = np.mean([auc2(oof[sp][ar][r_], lab, ["A"], ["I"]) for r_ in range(a.repeats)])
            ar_ = np.mean([auc2(oof[sp][ar][r_], lab, ["A"], ["G", "I"]) for r_ in range(a.repeats)])
            sr = np.mean([spearmanr(oof[sp][ar][r_], ordy)[0] for r_ in range(a.repeats)])
            table[(sp, ar)] = (ai, ar_, sr)
            print(f"{ar:11s} {ai:.3f}       {ar_:.3f}         {sr:+.3f}   (pooled, set-confounded {ap_:.3f})")
            res[f"{sp}_{ar}"] = dict(auc_AvI=float(ai), auc_AvI_pooled_setconfounded=float(ap_), auc_Avrest=float(ar_), spearman=float(sr))
    sp = "G35"
    mean_sc = {ar: oof[sp][ar].mean(axis=0) for ar in ARMS}
    print("\nprimary split G35, A vs I, 95 % interval (bootstrap over G60 clusters) and per set:")
    for ar in ARMS:
        bs = []
        for _ in range(a.n_boot):
            ix = np.concatenate([byg[g_] for g_ in rng_.choice(ug, len(ug))])
            v = strat_auc(mean_sc[ar], lab, sets_arr, ix)
            if np.isfinite(v):
                bs.append(v)
        lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) > 50 else (float("nan"), float("nan"))
        per = {s_: auc2(mean_sc[ar], lab, ["A"], ["I"], np.where(d0["set"].to_numpy() == s_)[0]) for s_ in ("E187", "E192", "E201", "E208")}
        res[f"G35_{ar}"].update(lo=lo, hi=hi, per_set=per)
        print(f"{ar:11s} {table[(sp, ar)][0]:.3f} [{lo:.3f}, {hi:.3f}]   " + "  ".join(f"{s_} {v:.3f}" for s_, v in per.items()))
    base = max(res["G35_SIM"]["auc_AvI"], res["G35_PROP"]["auc_AvI"])
    best = max(LEARNED, key=lambda x: res[f"G35_{x}"]["auc_AvI"])
    rb = res[f"G35_{best}"]
    if rb["auc_AvI"] >= 0.70 and rb["lo"] > 0.50 and rb["auc_AvI"] - base >= 0.05:
        verdict = "SIGNAL (a lead; six learned arms tried, needs replication)"
    elif rb["auc_AvI"] >= 0.60:
        verdict = "WEAK"
    else:
        verdict = "NONE"
    rep_ok = rb["per_set"]["E208"] >= 0.60
    reading = f"best learned arm {best}: A vs I {rb['auc_AvI']:.3f} [{rb['lo']:.3f}, {rb['hi']:.3f}] vs best baseline {base:.3f} -> {verdict}; E208 alone {rb['per_set']['E208']:.3f} ({'replicates' if rep_ok else 'does not replicate'}); ORD-BIN {res['G35_RIDGE_ORD']['auc_AvI'] - res['G35_RIDGE_BIN']['auc_AvI']:+.3f}; PAIR-RIDGE_ORD {res['G35_PAIR']['auc_AvI'] - res['G35_RIDGE_ORD']['auc_AvI']:+.3f}; RANDOM best {max(res[f'RANDOM_{x}']['auc_AvI'] for x in LEARNED):.3f}"
    res["reading"] = reading
    print("\nREADING (as declared): " + reading)
    out = d0.copy()
    for ar in ARMS:
        out[ar] = mean_sc[ar]
    out["g35"], out["g60"] = g35, g60
    out.to_csv(R / "e214_oof_scores.csv", index=False)
    (R / "e214_result.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote reports\\e214_oof_scores.csv, e214_result.json")


if __name__ == "__main__":
    main()
