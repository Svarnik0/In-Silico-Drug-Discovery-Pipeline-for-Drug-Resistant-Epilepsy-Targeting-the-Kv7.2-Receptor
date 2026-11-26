#!/usr/bin/env python
"""
E144 (declared in docs/experiment_log.md BEFORE it is run): E141 (BROAD, 17 series, 2 + 2 revealed members, 20 draws) gave BAG8 0.760, LOCAL (BAG8 + read-across, fixed recipe) 0.804 (+0.044 [-0.028, +0.129], H1 not met), wrong-label control 0.660 (LOCAL - SHUF +0.145 [+0.090, +0.201]). E144 asks whether a tabular in-context learner (TabPFN) that is shown the same 4 revealed members can learn how to combine BAG8 with read-across better than the fixed recipe. Evaluation only; BAG8 is not retrained.
Protocol identical to E141: the same series construction, the same qualifying rule (>= 4 actives, >= 5 inactives, BROAD labels), 20 random reveals per series of 2 actives + 2 inactives (all arms see the SAME reveal in every draw), AUC on the held-out members averaged over draws, equal-weight mean over series, bootstrap over series (5,000). Arms recomputed here: BAG8, LOCAL (as E141), TABPFN, TABPFN_SHUF (wrong-label control).
TABPFN: TabPFNClassifier (library defaults, CPU, fixed random_state) fitted in context on the 4 revealed compounds (label 1 = revealed active) with 3 features per compound: zBAG8 (BAG8 logit standardised over all members of the series), da = max Tanimoto (Morgan2, 2048) to the revealed actives, di = max Tanimoto to the revealed inactives; for the revealed rows themselves da and di are computed leave-one-out against the OTHER revealed members. The score of a held-out member is the predicted probability of class 1. TABPFN_SHUF: the same pipeline with the revealed labels permuted (a different assignment of 2 actives from the 4 revealed), features recomputed under the wrong labels.
Gates (fixed now): H1 TABPFN - BAG8 >= +0.03 with lower bound > 0; H2 TABPFN - LOCAL >= +0.02 with lower bound > 0; H3 TABPFN - TABPFN_SHUF >= +0.03 with lower bound > 0. Reading: TABPFN BEATS READ-ACROSS if H1, H2 and H3; TABPFN HELPS OVER BAG8 ONLY if H1 and H3 but not H2; NO GAIN otherwise; CANNOT BE RESOLVED if fewer than 8 qualifying series or the tabpfn package/weights are unavailable.
Power note (stated now): in E141 the half-width of the interval for LOCAL - BAG8 (about 0.078 with 17 series) implies a per-series SD of the paired difference of about 0.16; to exclude zero reliably for a true gain of +0.044 about 50 series would be needed. With 17 series only a true gain of about +0.075 or more can be expected to give a lower bound above 0. A failed H1/H2 here therefore cannot show that there is no gain; it only shows that none large enough to detect exists. This is why the gates demand the lower bound, and why a miss is read as NO GAIN (nothing shown), not as 'no effect'.
Predictions: BEATS ~10 %; HELPS OVER BAG8 ONLY ~15 %; NO GAIN ~70 %; CANNOT ~5 %.
Install on your machine first: pip install tabpfn (the first use downloads model weights; if the download needs a licence acceptance or token the script stops with the library's message; send it to me).
Usage: python scripts\\e144_tabpfn_few_shot.py [--workers 8] [--n-boot 5000] [--draws 20] [--quick]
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


MG_FP = None


def feats(sb_all_z, fps, rows, act, ina):
    """3 features [zBAG8, max sim to actives, max sim to inactives] for `rows`; act/ina are index lists of the (assumed) revealed actives / inactives; rows that are themselves in act/ina are compared with the others (leave-one-out)"""
    out = []
    for j in rows:
        a_ = [k for k in act if k != j]
        i_ = [k for k in ina if k != j]
        da = max(DataStructs.BulkTanimotoSimilarity(fps[j], [fps[k] for k in a_])) if a_ else 0.0
        di = max(DataStructs.BulkTanimotoSimilarity(fps[j], [fps[k] for k in i_])) if i_ else 0.0
        out.append([sb_all_z[j], da, di])
    return np.array(out, float)


def tabpfn_scores(Xtr, ytr, Xte, new_model):
    m = new_model()
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def series_draws(sb, y, fp, draws, rng, new_model):
    """mean held-out AUC over random reveals for BAG8, LOCAL, TABPFN, TABPFN_SHUF"""
    ia, ii = np.where(y == 1)[0], np.where(y == 0)[0]
    zall = zs(sb)
    out = {"BAG8": [], "LOCAL": [], "TABPFN": [], "TABPFN_SHUF": []}
    for _ in range(draws):
        ra, ri = rng.choice(ia, KA, replace=False), rng.choice(ii, KI, replace=False)
        rev = np.r_[ra, ri]
        te = np.setdiff1d(np.arange(len(y)), rev)
        if y[te].sum() < 2 or (1 - y[te]).sum() < 3:
            continue
        fte = [fp[j] for j in te]
        D = dscore(fte, [fp[j] for j in ra], [fp[j] for j in ri])
        zb = zs(sb[te])
        while True:
            pa = rng.choice(rev, KA, replace=False)
            if set(pa) != set(ra):
                break
        pi_ = [j for j in rev if j not in set(pa)]
        ytr = np.r_[np.ones(KA), np.zeros(KI)]
        Xtr = feats(zall, fp, list(ra) + list(ri), list(ra), list(ri))
        Xte = feats(zall, fp, list(te), list(ra), list(ri))
        sc_t = tabpfn_scores(Xtr, ytr, Xte, new_model)
        Xtr_s = feats(zall, fp, list(pa) + list(pi_), list(pa), list(pi_))
        Xte_s = feats(zall, fp, list(te), list(pa), list(pi_))
        sc_s = tabpfn_scores(Xtr_s, ytr, Xte_s, new_model)
        out["BAG8"].append(auc(y[te], zb))
        out["LOCAL"].append(auc(y[te], zb + zs(D)))
        out["TABPFN"].append(auc(y[te], sc_t))
        out["TABPFN_SHUF"].append(auc(y[te], sc_s))
    return {k: float(np.nanmean(v)) for k, v in out.items()} if len(out["BAG8"]) >= 5 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    try:
        from tabpfn import TabPFNClassifier
    except Exception as e:
        raise SystemExit(f"tabpfn is not installed ({e}). Run: pip install tabpfn   then rerun.")
    new_model = lambda: TabPFNClassifier(random_state=SEED)
    try:
        _m = new_model()
        _m.fit(np.array([[0.0, 0.1, 0.2], [1.0, 0.9, 0.1], [0.1, 0.2, 0.3], [0.9, 0.8, 0.2]]), np.array([0, 1, 0, 1]))
        _m.predict_proba(np.array([[0.5, 0.5, 0.5]]))
    except Exception as e:
        raise SystemExit(f"PREFLIGHT FAILED: TabPFN could not be fitted ({type(e).__name__}: {e}). Send this message; do not run further.")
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
    res = {"BROAD": [], "STRICT": []}
    for k, (act_members, near) in enumerate(series):
        idx = np.array([i for i in near if usable[i]])
        if len(idx) == 0:
            continue
        for variant in ("BROAD", "STRICT"):
            is_a = conf[idx] | (unret[idx] if variant == "BROAD" else False)
            sel = is_a | prim_in[idx]
            na, ni = int(is_a.sum()), int((~is_a & prim_in[idx]).sum())
            if na >= MIN_A and ni >= MIN_I:
                kidx, y = idx[sel], is_a[sel].astype(int)
                sm = [std[i] for i in kidx]
                cc, dd = compute_features(sm, a.workers)
                sb = bag_logit(bag, matrix(cc, dd, keep))
                r = series_draws(sb, y, [fps[i] for i in kidx], a.draws, rng, new_model)
                if r is not None:
                    r["k"], r["n"], r["full_bag8"] = k, len(kidx), auc(y, sb)
                    res[variant].append(r)
    print(f"qualifying series: BROAD {len(res['BROAD'])}, STRICT {len(res['STRICT'])}")

    def summarize(name, rs, gated):
        if len(rs) < MIN_SERIES:
            print(f"\n{name}: only {len(rs)} qualifying series (< {MIN_SERIES}): CANNOT BE RESOLVED")
            return "CANNOT BE RESOLVED"
        keys = ("BAG8", "LOCAL", "TABPFN", "TABPFN_SHUF")
        mean = {m: float(np.mean([r[m] for r in rs])) for m in keys}
        print(f"\n{name}: {len(rs)} series, equal-weight mean held-out AUC")
        print("   " + "  ".join(f"{m} {mean[m]:.3f}" for m in keys))
        brng = np.random.default_rng(SEED)
        def ci(f):
            v = [np.mean([f(rs[i]) for i in brng.choice(len(rs), len(rs))]) for _ in range(a.n_boot)]
            return np.percentile(v, [2.5, 97.5])
        res_h = {}
        for tag, x, y_, bar in (("H1", "TABPFN", "BAG8", 0.03), ("H2", "TABPFN", "LOCAL", 0.02), ("H3", "TABPFN", "TABPFN_SHUF", 0.03)):
            d = mean[x] - mean[y_]
            c = ci(lambda r, x=x, y_=y_: r[x] - r[y_])
            res_h[tag] = d >= bar and c[0] > 0
            print(f"   {tag} {x} - {y_} {d:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}] (bar +{bar}): {'MET' if res_h[tag] else 'NOT MET'}")
        v = "TABPFN BEATS READ-ACROSS" if all(res_h.values()) else "TABPFN HELPS OVER BAG8 ONLY" if (res_h["H1"] and res_h["H3"]) else "NO GAIN"
        print(f"   READING: {v}" + ("" if gated else " (descriptive)"))
        return v

    v = summarize("PRIMARY (BROAD labels)", res["BROAD"], True)
    summarize("SECONDARY (STRICT labels)", res["STRICT"], False)
    print(f"\nPrimary reading (as declared): {v}")
    pd.DataFrame(res["BROAD"]).to_csv(R / "e144_series_table.csv", index=False)
    (R / "e144_result.json").write_text(json.dumps(dict(reading=v), default=float))


if __name__ == "__main__":
    main()
