#!/usr/bin/env python
"""
E163 (declared in docs/experiment_log.md BEFORE it is run): retrospective ACTIVE-LEARNING simulation for within-series ranking (user item 9, computational part). E141 revealed 2 actives + 2 inactives at random, which is an oracle (labels chosen before they are known) and showed LOCAL (BAG8 + read-across to the revealed members) helps; E144 showed a few-shot learner gains nothing over it. Real use (a CRO measures 4 compounds of a series, then the rest is ranked) needs the 4 compounds chosen WITHOUT knowing their labels. Question: does choosing them by a rule beat choosing them at random?
Design: the 17 BROAD series (>= 4 actives, >= 5 inactives) of E141 (same data, BAG8 trained on dev only, same usable-compound rules). For each series, 4 members are 'measured' (labels revealed) by a strategy; the remaining members are scored by LOCAL = z(BAG8) + z(D), D = max Tanimoto (Morgan2) to the revealed actives minus max Tanimoto to the revealed inactives (0 for a class with no revealed member), z within the held-out members; metric = AUC on the held-out members, averaged over draws, then equal-weight mean over series. Strategies: RAND4 (4 random members, 50 draws, the fair baseline); TOP4 (the 4 with the highest BAG8 score); DIV4 (farthest-first on 1 - Tanimoto starting from the top-BAG8 member); MIX (the 2 top-BAG8 members, then 2 by farthest-first); BAL22 (E141 oracle, 2 random actives + 2 random inactives, 50 draws; upper reference, NOT achievable). A series-draw is used only if the held-out part keeps >= 2 actives and >= 3 inactives. Descriptive: BAG8 alone on the same held-out sets, the number of actives revealed by each strategy (mean), per-series table.
Gates (fixed now, per strategy s in {TOP4, DIV4, MIX}): s - RAND4 >= +0.02 with a bootstrap-over-series (5,000) lower bound > 0 -> that strategy HELPS. Reading: ACTIVE SELECTION HELPS (name the strategies that help) / NO GAIN OVER RANDOM. CANNOT BE RESOLVED if < 8 qualifying series.
Predictions: ACTIVE SELECTION HELPS ~25 % (most likely DIV4 or MIX); NO GAIN OVER RANDOM ~70 %; CANNOT ~5 %. Reasons: TOP4 may reveal only actives (D then carries no inactive information); BAG8 ranks unevenly within series (AUC < 0.5 in some).
Limits: series come from one library and are close analogues; BROAD labels contain unretested actives; 17 series; BAG8, not W (W lacks a per-series scoring path here); the simulation measures a workflow choice, not model quality; nothing is adopted. A real selection tool for the CRO round would be built only if a strategy helps.
Usage: python scripts\\e163_active_learning_series.py [--workers 8] [--n-boot 5000] [--draws 50] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from pubchem_kcnq2_fetch import outcome, per_cid, table
from screen_series_eval import auc, build_series
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
MG = G.GetMorganGenerator(radius=2, fpSize=2048)
MIN_A, MIN_I, MIN_SERIES = 4, 5, 8
KA = KI = 2
D_LOW = 0.03


def zs(v):
    sd = np.std(v)
    return (v - np.mean(v)) / (sd if sd > 0 else 1.0)


def dscore(fps_test, fps_a, fps_i):
    da = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fps_a)) for f in fps_test])
    di = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fps_i)) for f in fps_test])
    return da - di



STRATS = ("RAND4", "TOP4", "DIV4", "MIX", "BAL22")
K = 4


def farthest_first(fp, start, k):
    """greedy max-min (1 - Tanimoto) selection beginning with the members in start"""
    chosen = list(start)
    dmin = np.full(len(fp), np.inf)
    for c in chosen:
        dmin = np.minimum(dmin, 1 - np.array(DataStructs.BulkTanimotoSimilarity(fp[c], fp)))
    while len(chosen) < k:
        d = dmin.copy()
        d[chosen] = -1
        c = int(np.argmax(d))
        chosen.append(c)
        dmin = np.minimum(dmin, 1 - np.array(DataStructs.BulkTanimotoSimilarity(fp[c], fp)))
    return np.array(chosen)


def local_auc(sb, y, fp, rev):
    te = np.setdiff1d(np.arange(len(y)), rev)
    if y[te].sum() < 2 or (1 - y[te]).sum() < 3:
        return None
    ra, ri = [j for j in rev if y[j] == 1], [j for j in rev if y[j] == 0]
    fte = [fp[j] for j in te]
    da = np.array([max(DataStructs.BulkTanimotoSimilarity(f, [fp[j] for j in ra])) for f in fte]) if ra else np.zeros(len(te))
    di = np.array([max(DataStructs.BulkTanimotoSimilarity(f, [fp[j] for j in ri])) for f in fte]) if ri else np.zeros(len(te))
    zb = zs(sb[te])
    return dict(local=auc(y[te], zb + zs(da - di)), bag8=auc(y[te], zb), n_act=len(ra))


def series_strategies(sb, y, fp, draws, rng):
    ia, ii = np.where(y == 1)[0], np.where(y == 0)[0]
    top = np.argsort(-sb)
    out = {}
    fixed = {"TOP4": top[:K], "DIV4": farthest_first(fp, [int(top[0])], K), "MIX": farthest_first(fp, [int(top[0]), int(top[1])], K)}
    for s, rev in fixed.items():
        r = local_auc(sb, y, fp, rev)
        if r is not None:
            out[s] = r
    for s in ("RAND4", "BAL22"):
        rr = []
        for _ in range(draws):
            rev = rng.choice(len(y), K, replace=False) if s == "RAND4" else np.r_[rng.choice(ia, 2, replace=False), rng.choice(ii, 2, replace=False)]
            r = local_auc(sb, y, fp, rev)
            if r is not None:
                rr.append(r)
        if len(rr) >= 5:
            out[s] = {k: float(np.mean([x[k] for x in rr])) for k in rr[0]}
    return out if all(s in out for s in STRATS) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    raw = table(2239, ext)
    raw["out"] = outcome(raw)
    raw["PUBCHEM_CID"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["PUBCHEM_CID"]).drop_duplicates("PUBCHEM_CID").reset_index(drop=True)
    raw["cid"] = raw["PUBCHEM_CID"].astype(int)
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    o87, o82 = per_cid(table(2287, ext)), per_cid(table(2282, ext))
    raw["r87"] = raw["cid"].map(o87)
    raw["r82"] = raw["cid"].map(o82)
    prim_act = (raw["out"] == "active").to_numpy()
    prim_in = (raw["out"] == "inactive").to_numpy()
    art = (raw["r82"] == "active").to_numpy()
    failed = (raw["r87"] == "inactive").to_numpy() & ~art
    conf = prim_act & (raw["r87"] == "active").to_numpy() & ~art
    unret = prim_act & raw["r87"].isna().to_numpy()
    print(f"primary active {int(prim_act.sum())}: confirmed clean {int(conf.sum())}, never retested {int(unret.sum())}, parental-active {int((prim_act & art).sum())}, failed retest {int((prim_act & failed).sum())}")

    sp = pd.read_csv(P_ / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    devset = set(dev["smiles_std"].dropna())
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in raw[smi_col]]
    ok = np.array([m is not None for m in mols])
    fps = [MG.GetFingerprint(m) if m is not None else DataStructs.ExplicitBitVect(2048) for m in mols]
    std = [None] * len(raw)
    cand = np.where(ok & (prim_in | conf | unret))[0]
    for i in cand:
        try:
            m = standardize(raw.loc[i, smi_col])
            std[i] = Chem.MolToSmiles(m) if m is not None else None
        except Exception:
            std[i] = None
    in_dev = np.array([s in devset if s else False for s in std])
    usable = ok & ~in_dev & (prim_in | conf | unret)
    broad_act = np.where(usable & (conf | unret))[0]
    print(f"non-dev usable compounds {int(usable.sum())}; non-dev BROAD actives {len(broad_act)} (strict {int((usable & conf).sum())})")
    series = build_series(fps, broad_act)
    print(f"{len(series)} active clusters")

    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    ydev = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    c2 = fit(X, ydev, par)
    bag = fit_bag(X, ydev, par, n=3 if a.quick else 8)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), ydev)
    pf = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev.loc[ydev == 1, "smiles_std"]]
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def score(idx):
        sm = [std[i] for i in idx]
        cc, dd = compute_features(sm, a.workers)
        Xp = matrix(cc, dd, keep)
        return {"BAG8": bag_logit(bag, Xp), "C2": lg(c2.predict_proba(Xp)[:, 1]), "B0": b0.decision_function(scal.transform(props(sm))),
                "NN": np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], pf)) for i in idx])}

    rng = np.random.default_rng(SEED)
    res = []
    for k, (act_members, near) in enumerate(series):
        idx = np.array([i for i in near if usable[i]])
        if len(idx) == 0:
            continue
        is_a = conf[idx] | unret[idx]
        sel = is_a | prim_in[idx]
        na, ni = int(is_a.sum()), int((~is_a & prim_in[idx]).sum())
        if na >= MIN_A and ni >= MIN_I:
            kidx, y = idx[sel], is_a[sel].astype(int)
            sm = [std[i] for i in kidx]
            cc, dd = compute_features(sm, a.workers)
            sb = bag_logit(bag, matrix(cc, dd, keep))
            r = series_strategies(sb, y, [fps[i] for i in kidx], a.draws, rng)
            if r is not None:
                res.append(dict(k=k, n=len(kidx), **{f"{s}_{m}": r[s][m] for s in STRATS for m in ("local", "bag8", "n_act")}))
    print(f"qualifying series (BROAD labels): {len(res)}")
    if len(res) < MIN_SERIES:
        print("READING: CANNOT BE RESOLVED")
        return
    mean = {s: float(np.mean([r[f"{s}_local"] for r in res])) for s in STRATS}
    bagm = {s: float(np.mean([r[f"{s}_bag8"] for r in res])) for s in STRATS}
    nact = {s: float(np.mean([r[f"{s}_n_act"] for r in res])) for s in STRATS}
    print(f"\n{'strategy':8s} {'LOCAL':>7s} {'BAG8 alone':>10s} {'actives revealed':>17s}")
    for s in STRATS:
        print(f"{s:8s} {mean[s]:7.3f} {bagm[s]:10.3f} {nact[s]:17.2f}")
    brng = np.random.default_rng(SEED)
    helps = []
    for s in ("TOP4", "DIV4", "MIX"):
        d = np.array([r[f"{s}_local"] - r["RAND4_local"] for r in res])
        bs = [d[brng.integers(0, len(d), len(d))].mean() for _ in range(a.n_boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ok_ = d.mean() >= 0.02 and lo > 0
        if ok_:
            helps.append(s)
        print(f"  {s} - RAND4 {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'HELPS' if ok_ else 'no'}")
    reading = ("ACTIVE SELECTION HELPS (" + ", ".join(helps) + ")") if helps else "NO GAIN OVER RANDOM"
    print(f"\nREADING (as declared): {reading}")
    pd.DataFrame(res).to_csv(R / "e163_series_table.csv", index=False)
    (R / "e163_result.json").write_text(json.dumps(dict(reading=reading, mean=mean, helps=helps), default=float))


if __name__ == "__main__":
    main()
