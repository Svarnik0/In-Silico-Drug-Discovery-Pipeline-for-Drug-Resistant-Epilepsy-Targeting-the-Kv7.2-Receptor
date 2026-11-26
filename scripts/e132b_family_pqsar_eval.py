#!/usr/bin/env python
"""
E132b (declared in docs/experiment_log.md BEFORE it is run; needs e132a first): does a FAMILY-SPECIFIC profile-QSAR (Martin et al. 2019) rank Kv7 opener potency better than the property model PROPCH?
Profile: potassium-channel assays from ChEMBL (E132a cache) that are NOT KCNQ/Kv7 targets, with >= 50 exact compounds and pIC50 SD > 0.5, from documents that contain none of our KCNQ potency data; at most the 400 largest assays. Per profile assay, a random forest regressor (200 trees, Morgan radius 2, 1024-bit fingerprint, random_state 2026) is fitted on all that assay's compounds.
Second step (the target model, FAMPQ): for the training compounds of a KCNQ evaluation set (exact centred pEC50, leave-one-document-out exactly as E87/E97: the held-out document and every compound of it removed from training; the three gated literature panels as in E97), the profile of predicted pIC50s is the descriptor vector; only profile columns whose squared correlation with the centred pEC50 of the training compounds exceeds 0.05 are kept (fixed; no choice by test score); a PLS regression with 3 components (fixed) maps profile to potency; evaluation compounds get the same profile and the PLS score. FAMPQ_SCR: the same with the training labels permuted (5 permutations, mean) = chance control (Martin's Y-scrambling).
Sets and baselines: the 12 E87 groups + 3 gated panels (Liu, ML213, Amato), per-set Spearman rho, equal-weight mean with bootstrap over sets (5,000), against PROPCH, B0 and BAG8 from the existing pipeline (E97 values: PROPCH 0.347, B0 0.340, BAG8 0.223 pooled). Musella is reported separately.
F1: FAMPQ pooled mean rho >= 0.45 with bootstrap lower bound > 0 AND FAMPQ - PROPCH >= +0.05 with paired bootstrap lower bound > 0.
F2: FAMPQ - FAMPQ_SCR >= +0.15 (not a chance correlation).
Reading: USEFUL if F1 and F2; WEAK SIGNAL if FAMPQ - PROPCH >= +0.03 and F2 but not F1; otherwise NOT SHOWN. If fewer than 30 profile assays qualify: CANNOT BE RESOLVED (the profile is too thin).
Also printed (Martin's reporting advice): per set, median maximum Tanimoto similarity of the evaluation compounds to the PLS training compounds.
Predictions: USEFUL ~8%; WEAK SIGNAL ~20%; NOT SHOWN ~67%; CANNOT BE RESOLVED ~5%.
Declared limits: profile assays are other potassium channels (inhibition data, mostly hERG and Kv1.5), whose relation to Kv7 opener potency is indirect; profile models can use compounds that also appear in the KCNQ sets (allowed by Martin as the real use case; their count is printed); ChEMBL assays for Kv7 are few and small (the 12 groups), far below the 50-value rule on which pQSAR was built.
Usage: python scripts\\e132b_family_pqsar_eval.py [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor

from analog_ranking_suite import MIN_GROUP, MIN_GROUPS, MIN_RANGE, build_scorer, counts_fp, std_smiles, to_uM
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from potency_graded_eval import parse_potency
from potency_replication_eval import PANELS, add_labels, fit_models, load_all, spear
from transfer_chembl_test import SEED

RDLogger.DisableLog("rdApp.*")
MG2 = G.GetMorganGenerator(radius=2, fpSize=2048)
MG1024 = G.GetMorganGenerator(radius=2, fpSize=1024)
KCNQ = re.compile(r"KCNQ|Kv7|KQT", re.I)
MIN_ASSAY, MIN_SD, MAX_ASSAYS, R2_THR, NCOMP = 50, 0.5, 400, 0.05, 3


def fampq_predict(Ptr, ytr, Pev, thr=R2_THR, ncomp=NCOMP):
    """reduced-profile PLS: keep profile columns with r^2 > thr against ytr, PLS on those, predict Pev"""
    y = np.asarray(ytr, float)
    sd = Ptr.std(axis=0)
    ok = sd > 1e-9
    r2 = np.zeros(Ptr.shape[1])
    if y.std() > 0:
        c = np.corrcoef(Ptr[:, ok].T, y)[-1, :-1]
        r2[ok] = np.nan_to_num(c) ** 2
    keep = np.where(r2 > thr)[0]
    if len(keep) == 0 or len(y) < 5:
        return np.zeros(len(Pev)), 0
    pls = PLSRegression(n_components=min(ncomp, len(keep), len(y) - 1)).fit(Ptr[:, keep], y)
    return pls.predict(Pev[:, keep]).ravel(), len(keep)


def build_profile(R, kcnq_docs, workers, quick):
    cf = R / "e132_family_cache.json"
    if not cf.exists():
        raise SystemExit("reports\\e132_family_cache.json missing: run scripts\\e132a_family_fetch.py first")
    c = json.loads(cf.read_text())
    rows = []
    for tid, rr in c["rows"].items():
        nm = c["targets"].get(tid) or ""
        if KCNQ.search(nm):
            continue
        rows += rr
    d = pd.DataFrame(rows)
    d = d[d["standard_relation"].eq("=")].copy()
    d["uM"] = [to_uM(v, u) for v, u in zip(d["standard_value"], d["standard_units"])]
    d = d[d["uM"] > 0].dropna(subset=["canonical_smiles", "assay_chembl_id", "molecule_chembl_id"])
    d["p"] = 6 - np.log10(d["uM"])
    n0 = d["assay_chembl_id"].nunique()
    d = d[~d["document_chembl_id"].isin(kcnq_docs)]
    n1 = d["assay_chembl_id"].nunique()
    d = d.groupby(["assay_chembl_id", "molecule_chembl_id"]).agg(smiles=("canonical_smiles", "first"), p=("p", "median")).reset_index()
    g = d.groupby("assay_chembl_id")["p"].agg(["size", "std"])
    ok = g[(g["size"] >= MIN_ASSAY) & (g["std"] > MIN_SD)].sort_values("size", ascending=False).head(MAX_ASSAYS)
    print(f"profile: {n0} non-KCNQ potassium-channel assays; {n1} after removing documents shared with our KCNQ data; {len(ok)} qualify (>= {MIN_ASSAY} compounds, SD > {MIN_SD}; cap {MAX_ASSAYS})")
    if len(ok) < 30:
        raise SystemExit(f"READING: CANNOT BE RESOLVED (only {len(ok)} profile assays qualify; need 30)")
    d = d[d["assay_chembl_id"].isin(ok.index)].copy()
    d["std"] = [std_smiles(s) for s in d["smiles"]]
    d = d.dropna(subset=["std"])
    fps = {}
    for s in d["std"].unique():
        fps[s] = np.array(MG1024.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)), dtype=np.float32)
    models = []
    for i, (aid, x) in enumerate(d.groupby("assay_chembl_id")):
        X = np.stack([fps[s] for s in x["std"]])
        rf = RandomForestRegressor(n_estimators=60 if quick else 200, n_jobs=workers, random_state=SEED).fit(X, x["p"].to_numpy())
        models.append(rf)
        if i % 50 == 0:
            print(f"   profile model {i + 1}/{len(ok)}", flush=True)
    return models, set(d["std"])


def profile_matrix(models, smiles):
    X = np.stack([np.array(MG1024.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)), dtype=np.float32) for s in smiles])
    return np.column_stack([m.predict(X) for m in models])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    scorer, devset = build_scorer(R, P_, a.workers, a.quick)
    d = add_labels(load_all(R))
    d["in_dev"] = d["std"].isin(devset)
    models, prof_set = build_profile(R, set(d["document_chembl_id"]), a.workers, a.quick)
    pan = []
    for name, f, kind, gated in PANELS:
        pdf = pd.read_csv(R / f)
        pdf["y"] = [parse_potency(t, kind) for t in pdf["value_printed"]]
        pdf["std"] = [std_smiles(x) for x in pdf["smiles"]]
        pdf = pdf.dropna(subset=["y", "std"]).drop_duplicates("std")
        pdf["ik"] = [MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in pdf["std"]]
        pdf = pdf[~pdf["std"].isin(devset)]
        pan.append((name, pdf, gated))
    uni = sorted(set(d["std"]) | set().union(*[set(p[1]["std"]) for p in pan]))
    Pm = dict(zip(uni, profile_matrix(models, uni)))
    shared = len(set(d["std"]) & prof_set)
    print(f"KCNQ potency compounds {d['std'].nunique()}; of them also in the profile assays' training data: {shared}")
    Xc_all = np.log1p(counts_fp(list(d["std"])))
    P_all = props(list(d["std"]))
    ex = d[d["rel"].eq("=")]
    cnt = ex.groupby("assay_chembl_id")["molecule_chembl_id"].nunique()
    ev = ex[~ex["in_dev"] & ex["assay_chembl_id"].map(cnt).ge(3)]
    g = ev.groupby("assay_chembl_id").agg(n=("p", "size"), rng=("p", lambda s: s.max() - s.min()), doc=("document_chembl_id", "first")).reset_index()
    g = g[(g["n"] >= MIN_GROUP) & (g["rng"] >= MIN_RANGE)]
    uniq = sorted(set(ev[ev["assay_chembl_id"].isin(g["assay_chembl_id"])]["std"]))
    S = scorer(uniq)
    sc = {k: dict(zip(uniq, v)) for k, v in S.items()}
    MODS = ["FAMPQ", "FAMPQ_SCR", "PROPCH", "B0", "BAG8"]

    def fam_scores(tr_rows, sm, y_for_nothing=None):
        trx = tr_rows[tr_rows["rel"].eq("=") & tr_rows["centred"].notna()].drop_duplicates(["assay_chembl_id", "std"])
        Ptr = np.stack([Pm[s] for s in trx["std"]])
        ytr = trx["centred"].to_numpy(float)
        Pev = np.stack([Pm[s] for s in sm])
        real, nk = fampq_predict(Ptr, ytr, Pev)
        scr = [fampq_predict(Ptr, rng.permutation(ytr), Pev)[0] for _ in range(5)]
        trfp = [MG2.GetFingerprint(Chem.MolFromSmiles(s)) for s in trx["std"].unique()]
        ms = float(np.median([max(DataStructs.BulkTanimotoSimilarity(MG2.GetFingerprint(Chem.MolFromSmiles(s)), trfp)) for s in sm]))
        return real, scr, nk, ms

    rows = []
    for doc, gd in g.groupby("doc"):
        test_cmpd = set(d.loc[d["document_chembl_id"] == doc, "ik"])
        trm = ((d["document_chembl_id"] != doc) & (~d["ik"].isin(test_cmpd))).to_numpy()
        tr = d[trm].reset_index(drop=True)
        predict, _ = fit_models(tr, Xc_all[trm], P_all[trm])
        for assay in gd["assay_chembl_id"]:
            e = ev[ev["assay_chembl_id"] == assay].drop_duplicates("std")
            sm, y = list(e["std"]), e["p"].to_numpy()
            pr = predict(np.log1p(counts_fp(sm)), props(sm))
            real, scr, nk, ms = fam_scores(tr, sm)
            rows.append(dict(set=assay, kind="group", n=len(y), kept_cols=nk, med_max_sim=ms, FAMPQ=spear(y, real), FAMPQ_SCR=float(np.mean([spear(y, s_) for s_ in scr])),
                             PROPCH=spear(y, pr["PROPCH"]), B0=spear(y, np.array([sc["B0"][s] for s in sm])), BAG8=spear(y, np.array([sc["BAG8"][s] for s in sm]))))
    all_ik = set().union(*[set(p[1]["ik"]) for p in pan])
    bad = set(d.loc[d["ik"].isin(all_ik), "document_chembl_id"])
    trm = (~d["document_chembl_id"].isin(bad) & ~d["ik"].isin(all_ik)).to_numpy()
    trp = d[trm].reset_index(drop=True)
    predict_p, _ = fit_models(trp, Xc_all[trm], P_all[trm])
    for name, pdf, gated in pan:
        if len(pdf) < 6 or pdf["y"].nunique() < 4:
            continue
        sm, y = list(pdf["std"]), pdf["y"].to_numpy(float)
        pr = predict_p(np.log1p(counts_fp(sm)), props(sm))
        s2 = scorer(sm)
        real, scr, nk, ms = fam_scores(trp, sm)
        rows.append(dict(set=name, kind="panel" if gated else "panel_separate", n=len(y), kept_cols=nk, med_max_sim=ms, FAMPQ=spear(y, real), FAMPQ_SCR=float(np.mean([spear(y, s_) for s_ in scr])),
                         PROPCH=spear(y, pr["PROPCH"]), B0=spear(y, s2["B0"]), BAG8=spear(y, s2["BAG8"])))
    T = pd.DataFrame(rows)
    T.to_csv(R / "e132_potency_sets.csv", index=False)
    print("\nset | kind | n | kept profile columns | median max similarity to training | " + " ".join(f"{m:>9s}" for m in MODS))
    for _, r in T.iterrows():
        print(f"{str(r['set'])[:22]:22s} {r['kind']:14s} {int(r['n']):3d} {int(r['kept_cols']):4d} {r['med_max_sim']:.2f} | " + " ".join(f"{r[m]:+9.2f}" for m in MODS))
    main_sets = T[T["kind"].isin(["group", "panel"])]
    arr = main_sets[MODS].to_numpy(float)
    ix = {m: i for i, m in enumerate(MODS)}
    mean = arr.mean(axis=0)
    idx = rng.integers(0, len(arr), (a.n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    print(f"\npooled mean rho over {len(main_sets)} sets (bootstrap over sets)")
    for m in MODS:
        lo, hi = np.percentile(boots[:, ix[m]], [2.5, 97.5])
        print(f"   {m:10s} {mean[ix[m]]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    dpc = boots[:, ix["FAMPQ"]] - boots[:, ix["PROPCH"]]
    lo_p = float(np.percentile(dpc, 2.5))
    lo_f = float(np.percentile(boots[:, ix["FAMPQ"]], 2.5))
    d_pc = mean[ix["FAMPQ"]] - mean[ix["PROPCH"]]
    d_sc = mean[ix["FAMPQ"]] - mean[ix["FAMPQ_SCR"]]
    f1 = mean[ix["FAMPQ"]] >= 0.45 and lo_f > 0 and d_pc >= 0.05 and lo_p > 0
    f2 = d_sc >= 0.15
    print(f"   FAMPQ - PROPCH {d_pc:+.3f} [{lo_p:+.3f}, ..]; FAMPQ - FAMPQ_SCR {d_sc:+.3f}")
    print(f"F1 (FAMPQ >= 0.45 with lower bound > 0, and >= PROPCH + 0.05 with lower bound > 0): {f1}; F2 (>= scrambled + 0.15): {f2}")
    reading = "USEFUL" if (f1 and f2) else "WEAK SIGNAL" if (d_pc >= 0.03 and f2) else "NOT SHOWN"
    print(f"READING (as declared): {reading}")
    sep = T[T["kind"] == "panel_separate"]
    if len(sep):
        print("Musella (separate): " + ", ".join(f"{m} {sep[m].iloc[0]:+.2f}" for m in MODS))
    (R / "e132_result.json").write_text(json.dumps(dict(reading=reading, f1=bool(f1), f2=bool(f2), mean={m: float(mean[ix[m]]) for m in MODS})))


if __name__ == "__main__":
    main()
