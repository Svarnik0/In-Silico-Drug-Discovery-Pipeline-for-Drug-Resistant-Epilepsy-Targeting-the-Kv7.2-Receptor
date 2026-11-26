#!/usr/bin/env python
"""
E97: does a score-level blend of BAG8 (HTS-trained hit model) and a potency model (PROPCH or PROPSTRUCT, trained on ChEMBL potencies) give better quality than either alone? Declared in docs/experiment_log.md BEFORE it is run.
Blend = z(BAG8) + z(potency model), equal weights fixed in advance; z-scores are taken over the compounds of one evaluation set (one assay, one panel, one series or the E78 pool), using scores only, never labels.
Endpoints: (1) potency ranking, Spearman rho on 15 sets = the 12 E87 groups (leave-one-document-out) + 3 gated literature panels (Liu, ML213, Amato; panel compounds and their ChEMBL documents removed from training); Musella reported separately;
(2) no-harm checks on hit ranking: P vs R and P vs H_art AUC (E78 non-dev groups) and within-series AUC on the E86 screen series (BROAD labels, dev excluded by CID).
Usage: python scripts/potency_blend_eval.py [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.metrics import roc_auc_score

from analog_ranking_suite import MIN_GROUP, MIN_RANGE, MIN_GROUPS, build_scorer, counts_fp, std_smiles
from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from potency_graded_eval import load_screen, parse_potency
from potency_replication_eval import PANELS, add_labels, fit_models, load_all, spear
from screen_series_eval import MIN_A, MIN_I, MIN_SERIES, build_series
from transfer_chembl_test import SEED

RDLogger.DisableLog("rdApp.*")
MG = G.GetMorganGenerator(radius=2, fpSize=2048)
SINGLE = ["BAG8", "PROPCH", "PROPSTRUCT", "B0"]
BLENDS = ["BL_PROPCH", "BL_PROPSTRUCT"]
SENS = ["BL_PROPCH_w25", "BL_PROPCH_w75"]
ALL = SINGLE + BLENDS + SENS


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0.0


def with_blends(sc):
    sc = dict(sc)
    sc["BL_PROPCH"] = z(sc["BAG8"]) + z(sc["PROPCH"])
    sc["BL_PROPSTRUCT"] = z(sc["BAG8"]) + z(sc["PROPSTRUCT"])
    sc["BL_PROPCH_w25"] = 0.25 * z(sc["BAG8"]) + 0.75 * z(sc["PROPCH"])
    sc["BL_PROPCH_w75"] = 0.75 * z(sc["BAG8"]) + 0.25 * z(sc["PROPCH"])
    return sc


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    rng = np.random.default_rng(SEED)
    scorer, devset = build_scorer(R, P_, a.workers, a.quick)

    d = add_labels(load_all(R))
    d["in_dev"] = d["std"].isin(devset)
    Xc_all = np.log1p(counts_fp(list(d["std"])))
    P_all = props(list(d["std"]))

    # ------------------------------------------------------------------ 1. potency sets
    ex = d[d["rel"].eq("=")]
    cnt = ex.groupby("assay_chembl_id")["molecule_chembl_id"].nunique()
    ev = ex[~ex["in_dev"] & ex["assay_chembl_id"].map(cnt).ge(3)]
    g = ev.groupby("assay_chembl_id").agg(n=("p", "size"), rng=("p", lambda s: s.max() - s.min()), doc=("document_chembl_id", "first")).reset_index()
    g = g[(g["n"] >= MIN_GROUP) & (g["rng"] >= MIN_RANGE)]
    uniq = sorted(set(ev[ev["assay_chembl_id"].isin(g["assay_chembl_id"])]["std"]))
    S = scorer(uniq)
    sc = {k: dict(zip(uniq, v)) for k, v in S.items()}
    rows = []
    for doc, gd in g.groupby("doc"):
        test_cmpd = set(d.loc[d["document_chembl_id"] == doc, "ik"])
        trm = ((d["document_chembl_id"] != doc) & (~d["ik"].isin(test_cmpd))).to_numpy()
        predict, _ = fit_models(d[trm].reset_index(drop=True), Xc_all[trm], P_all[trm])
        for assay in gd["assay_chembl_id"]:
            e = ev[ev["assay_chembl_id"] == assay].drop_duplicates("std")
            sm = list(e["std"])
            pr = predict(np.log1p(counts_fp(sm)), props(sm))
            s_ = with_blends({"BAG8": np.array([sc["BAG8"][s] for s in sm]), "B0": np.array([sc["B0"][s] for s in sm]), "PROPCH": pr["PROPCH"], "PROPSTRUCT": pr["PROPSTRUCT"]})
            rows.append({"set": assay, "kind": "group", **{m: spear(e["p"].to_numpy(), s_[m]) for m in ALL}})
    # panels
    pan = []
    for name, f, kind, gated in PANELS:
        pdf = pd.read_csv(R / f)
        pdf["y"] = [parse_potency(t, kind) for t in pdf["value_printed"]]
        pdf["std"] = [std_smiles(x) for x in pdf["smiles"]]
        pdf = pdf.dropna(subset=["y", "std"]).drop_duplicates("std")
        pdf["ik"] = [MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in pdf["std"]]
        pdf = pdf[~pdf["std"].isin(devset)]
        pan.append((name, pdf, gated))
    all_ik = set().union(*[set(p[1]["ik"]) for p in pan])
    bad = set(d.loc[d["ik"].isin(all_ik), "document_chembl_id"])
    trm = (~d["document_chembl_id"].isin(bad) & ~d["ik"].isin(all_ik)).to_numpy()
    predict_p, _ = fit_models(d[trm].reset_index(drop=True), Xc_all[trm], P_all[trm])
    for name, pdf, gated in pan:
        if len(pdf) < 6 or pdf["y"].nunique() < 4:
            continue
        sm = list(pdf["std"])
        pr = predict_p(np.log1p(counts_fp(sm)), props(sm))
        s2 = scorer(sm)
        s_ = with_blends({"BAG8": s2["BAG8"], "B0": s2["B0"], "PROPCH": pr["PROPCH"], "PROPSTRUCT": pr["PROPSTRUCT"]})
        rows.append({"set": name, "kind": "panel" if gated else "panel_separate", **{m: spear(pdf["y"].to_numpy(float), s_[m]) for m in ALL}})
    T = pd.DataFrame(rows)
    T.to_csv(R / "e97_potency_sets.csv", index=False)
    print("== 1. potency ranking, Spearman rho per set")
    print("   set kind | " + " ".join(f"{m:>13s}" for m in ALL))
    for _, r in T.iterrows():
        print(f"   {r['set'][:22]:22s} {r['kind']:15s} | " + " ".join(f"{r[m]:+13.2f}" for m in ALL))
    main_sets = T[T["kind"].isin(["group", "panel"])]
    arr = main_sets[ALL].to_numpy(float)
    mean = arr.mean(axis=0)
    idxb = rng.integers(0, len(arr), (a.n_boot, len(arr)))
    boots = arr[idxb].mean(axis=1)
    ix = {m: i for i, m in enumerate(ALL)}
    print(f"\n   pooled mean rho over {len(main_sets)} sets (12 groups + 3 gated panels, equal weight; bootstrap over sets)")
    for m in ALL:
        lo, hi = np.percentile(boots[:, ix[m]], [2.5, 97.5])
        print(f"   {m:14s} {mean[ix[m]]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for sub in ("group", "panel"):
        s_ = T[T["kind"] == sub]
        print(f"   subset {sub} (n {len(s_)}): " + ", ".join(f"{m} {s_[m].mean():+.3f}" for m in ALL))
    sep = T[T["kind"] == "panel_separate"]
    if len(sep):
        print("   Musella (separate): " + ", ".join(f"{m} {sep[m].iloc[0]:+.2f}" for m in ALL))
    print(f"   correlation across sets of per-set rho, BAG8 vs PROPCH {np.corrcoef(arr[:, ix['BAG8']], arr[:, ix['PROPCH']])[0, 1]:+.2f}, BAG8 vs PROPSTRUCT {np.corrcoef(arr[:, ix['BAG8']], arr[:, ix['PROPSTRUCT']])[0, 1]:+.2f}")
    best_single = max(SINGLE, key=lambda m: mean[ix[m]])
    g1 = {}
    for b in BLENDS:
        diff = boots[:, ix[b]] - boots[:, ix[best_single]]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        lo_b = np.percentile(boots[:, ix[b]], 2.5)
        g1[b] = len(main_sets) >= MIN_GROUPS and mean[ix[b]] >= mean[ix[best_single]] + 0.03 and lo_b > 0
        print(f"   {b} - best single ({best_single}) {mean[ix[b]] - mean[ix[best_single]]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    # weight sensitivity (descriptive)
    print("   weight sensitivity (descriptive, no gate): BL_PROPCH_w25 / w75 = weight on BAG8 0.25 / 0.75, shown in the table above")

    # ------------------------------------------------------------------ 2. no-harm checks
    print("\n== 2. hit-ranking no-harm checks")
    predict_all, _ = fit_models(d.reset_index(drop=True), Xc_all, P_all)
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "H_art", "R"])].reset_index(drop=True)
    sm = list(s78["smi"])
    pr = predict_all(np.log1p(counts_fp(sm)), props(sm))
    s2 = scorer(sm)
    sp78 = with_blends({"BAG8": s2["BAG8"], "B0": s2["B0"], "PROPCH": pr["PROPCH"], "PROPSTRUCT": pr["PROPSTRUCT"]})
    grp = s78["group"].to_numpy()
    out78 = {}
    for name, g1_, g0_ in (("P vs R", "P", "R"), ("P vs H_art", "P", "H_art")):
        sel = np.isin(grp, [g1_, g0_])
        out78[name] = {m: auc((grp[sel] == g1_).astype(int), sp78[m][sel]) for m in ALL}
        print(f"   {name:11s} " + " ".join(f"{m} {out78[name][m]:.3f}" for m in ALL))

    prim_act = None
    raw, smi_col = load_screen(ext)
    sp = pd.read_csv(P_ / "hts_split.csv")
    cidc = [c for c in sp.columns if c.lower() in ("cid", "pubchem_cid")]
    if not cidc:
        raise SystemExit("hts_split.csv has no CID column (stop)")
    devcids = set(pd.to_numeric(sp.loc[sp["split"] == "dev", cidc[0]], errors="coerce").dropna().astype(int))
    prim_act = raw["out"].eq("active").to_numpy()
    prim_in = raw["out"].eq("inactive").to_numpy()
    art = raw["r82"].eq("active").to_numpy()
    conf = prim_act & raw["r87"].eq("active").to_numpy() & ~art
    unret = prim_act & raw["r87"].isna().to_numpy()
    mol_raw = [Chem.MolFromSmiles(x) if isinstance(x, str) else None for x in raw[smi_col]]
    ok = np.array([m is not None for m in mol_raw])
    fps = [MG.GetFingerprint(m) if m is not None else DataStructs.ExplicitBitVect(2048) for m in mol_raw]
    usable = ok & ~raw["cid"].isin(devcids).to_numpy() & (prim_in | conf | unret)
    broad_act = np.where(usable & (conf | unret))[0]
    series = build_series(fps, broad_act)
    qual = []
    for k, (members, near) in enumerate(series):
        idx = np.array([i for i in near if usable[i]])
        if len(idx) == 0:
            continue
        is_a = conf[idx] | unret[idx]
        keep = is_a | prim_in[idx]
        if int(is_a.sum()) >= MIN_A and int((~is_a & prim_in[idx]).sum()) >= MIN_I:
            qual.append((k, idx[keep], is_a[keep].astype(int)))
    print(f"   qualifying screen series: {len(qual)} (E86 had 35)")
    sres = []
    for k, idx, y in qual:
        smx = []
        for i in idx:
            try:
                m = standardize(raw.loc[i, smi_col])
                smx.append(Chem.MolToSmiles(m) if m is not None else None)
            except Exception:
                smx.append(None)
        okm = np.array([s is not None for s in smx])
        if okm.sum() < 8 or y[okm].sum() < MIN_A:
            continue
        sm_ok = [s for s in smx if s]
        pr = predict_all(np.log1p(counts_fp(sm_ok)), props(sm_ok))
        s3 = scorer(sm_ok)
        s_ = with_blends({"BAG8": s3["BAG8"], "B0": s3["B0"], "PROPCH": pr["PROPCH"], "PROPSTRUCT": pr["PROPSTRUCT"]})
        sres.append({"series": k, **{m: auc(y[okm], s_[m]) for m in ALL}})
    SR = pd.DataFrame(sres)
    SR.to_csv(R / "e97_series_table.csv", index=False)
    ser_mean = {}
    if len(SR) >= MIN_SERIES:
        a_ = SR[ALL].to_numpy(float)
        bi = rng.integers(0, len(a_), (a.n_boot, len(a_)))
        bb = a_[bi].mean(axis=1)
        ser_mean = {m: float(a_[:, i].mean()) for i, m in enumerate(ALL)}
        print(f"   within-series AUC ({len(SR)} series): " + "  ".join(f"{m} {ser_mean[m]:.3f}" for m in ALL))
        for b in BLENDS:
            lo, hi = np.percentile(bb[:, ix[b]] - bb[:, ix["BAG8"]], [2.5, 97.5])
            print(f"   {b} - BAG8: {ser_mean[b] - ser_mean['BAG8']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    else:
        print(f"   only {len(SR)} qualifying series (< {MIN_SERIES}): descriptive")

    # ------------------------------------------------------------------ readings
    print("\n== PRE-DECLARED READINGS (E97), descriptive; nothing adopted ==")
    print(f"   best single potency scorer on the 15 sets: {best_single} {mean[ix[best_single]]:+.3f}")
    for b in BLENDS:
        g2a = out78["P vs R"][b] >= out78["P vs R"]["BAG8"] - 0.01
        g2b = bool(ser_mean) and ser_mean[b] >= ser_mean["BAG8"] - 0.01
        print(f"   {b}: G1 pooled potency rho >= best single + 0.03 with bootstrap lower bound > 0: {g1[b]} ({mean[ix[b]]:+.3f}); G2 no harm: P vs R {g2a} ({out78['P vs R'][b] - out78['P vs R']['BAG8']:+.3f}), within-series {g2b} ({(ser_mean.get(b, np.nan) - ser_mean.get('BAG8', np.nan)):+.3f})  ->  OVERALL {g1[b] and g2a and g2b}")

if __name__ == "__main__":
    main()
