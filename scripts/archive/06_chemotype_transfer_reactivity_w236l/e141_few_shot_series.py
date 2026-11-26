#!/usr/bin/env python
"""
E141 (declared in docs/experiment_log.md BEFORE it is run): issue 7, within-series ranking. E86/E89 showed BAG8 ranks members of the 35 screen-derived series with mean AUC 0.755 but unevenly (AUC < 0.5 in at least 6 series; edge over the property model B0 only in alert-free series). Question: if a handful of series members have been measured (what a chemist or CRO would have after a first round), does adding a read-across term from those few labelled members improve the ranking of the REST of the series beyond BAG8 alone? Evaluation only; BAG8 is not changed or retrained; series, labels, scores and usable-compound rules are exactly those of E86 (screen_series_eval.py, dev excluded by SMILES as in E86; see the E133 caveat on structure keys).
Design: for each qualifying BROAD series with >= 4 actives and >= 5 inactives (so that at least 2 actives and 3 inactives remain held out), 20 random draws: reveal 2 actives and 2 inactives; the rest of the series is the test set. Scores (z-scored within the series): BAG8; LOCAL = z(BAG8) + z(D) with D = max Tanimoto (Morgan2, 2048) to the revealed actives minus max Tanimoto to the revealed inactives (no fitting; weight 1 fixed now); KNN = z(D) alone (descriptive); SHUF = the LOCAL recipe with the revealed labels permuted at random (different from the truth) as the wrong-label control. AUC on the held-out members, averaged over the 20 draws, then equal-weight mean over series; bootstrap over series (5,000).
Gates (fixed now): H1 LOCAL - BAG8 >= +0.03 with lower bound > 0; H2 LOCAL - SHUF >= +0.03 with lower bound > 0. Reading: LOCAL HELPS if H1 and H2; READ-ACROSS NOT LABEL-SPECIFIC if H1 but not H2; NO GAIN otherwise; CANNOT BE RESOLVED if fewer than 8 qualifying series.
Descriptive (no gate): LOCAL - BAG8 in the series where BAG8 over the whole series has AUC < 0.5 ('rescue', reported if >= 3 such series); STRICT-label variant; per-series table.
Predictions: LOCAL HELPS ~60 %; READ-ACROSS NOT LABEL-SPECIFIC ~8 %; NO GAIN ~27 %; CANNOT BE RESOLVED ~5 %. Limits: series come from one library, members are close analogues (similar chemistry makes read-across easy: this measures a workflow benefit, not model quality of BAG8 itself); labels BROAD contain unretested actives; 4 revealed compounds is a deliberately small round.
Usage: python scripts\\e141_few_shot_series.py [--workers 8] [--n-boot 5000] [--draws 20] [--quick]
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


def series_draws(sb, y, fp, draws, rng):
    """mean held-out AUC over random reveals for BAG8, LOCAL, KNN, SHUF"""
    ia, ii = np.where(y == 1)[0], np.where(y == 0)[0]
    out = {"BAG8": [], "LOCAL": [], "KNN": [], "SHUF": []}
    for _ in range(draws):
        ra, ri = rng.choice(ia, KA, replace=False), rng.choice(ii, KI, replace=False)
        rev = np.r_[ra, ri]
        te = np.setdiff1d(np.arange(len(y)), rev)
        if y[te].sum() < 2 or (1 - y[te]).sum() < 3:
            continue
        fte = [fp[j] for j in te]
        D = dscore(fte, [fp[j] for j in ra], [fp[j] for j in ri])
        zb = zs(sb[te])
        # wrong labels: permute which revealed compounds are called active (must differ from the truth)
        while True:
            pa = rng.choice(rev, KA, replace=False)
            if set(pa) != set(ra):
                break
        pi_ = np.array([j for j in rev if j not in set(pa)])
        Ds = dscore(fte, [fp[j] for j in pa], [fp[j] for j in pi_])
        out["BAG8"].append(auc(y[te], zb))
        out["LOCAL"].append(auc(y[te], zb + zs(D)))
        out["KNN"].append(auc(y[te], D))
        out["SHUF"].append(auc(y[te], zb + zs(Ds)))
    return {k: float(np.nanmean(v)) for k, v in out.items()} if len(out["BAG8"]) >= 5 else None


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
                r = series_draws(sb, y, [fps[i] for i in kidx], a.draws, rng)
                if r is not None:
                    r["k"], r["n"], r["full_bag8"] = k, len(kidx), auc(y, sb)
                    res[variant].append(r)
    print(f"qualifying series: BROAD {len(res['BROAD'])}, STRICT {len(res['STRICT'])}")

    def summarize(name, rs, gated):
        if len(rs) < MIN_SERIES:
            print(f"\n{name}: only {len(rs)} qualifying series (< {MIN_SERIES}): CANNOT BE RESOLVED")
            return "CANNOT BE RESOLVED"
        keys = ("BAG8", "LOCAL", "KNN", "SHUF")
        mean = {m: float(np.mean([r[m] for r in rs])) for m in keys}
        print(f"\n{name}: {len(rs)} series, equal-weight mean held-out AUC")
        print("   " + "  ".join(f"{m} {mean[m]:.3f}" for m in keys))
        brng = np.random.default_rng(SEED)
        def ci(f):
            v = [np.mean([f(rs[i]) for i in brng.choice(len(rs), len(rs))]) for _ in range(a.n_boot)]
            return np.percentile(v, [2.5, 97.5])
        d1, d2 = mean["LOCAL"] - mean["BAG8"], mean["LOCAL"] - mean["SHUF"]
        c1, c2_ = ci(lambda r: r["LOCAL"] - r["BAG8"]), ci(lambda r: r["LOCAL"] - r["SHUF"])
        print(f"   H1 LOCAL - BAG8 {d1:+.3f} [{c1[0]:+.3f}, {c1[1]:+.3f}]; H2 LOCAL - SHUF {d2:+.3f} [{c2_[0]:+.3f}, {c2_[1]:+.3f}]")
        weak = [r for r in rs if r["full_bag8"] < 0.5]
        if len(weak) >= 3:
            print(f"   rescue: {len(weak)} series with whole-series BAG8 AUC < 0.5: LOCAL - BAG8 {np.mean([r['LOCAL'] - r['BAG8'] for r in weak]):+.3f}")
        h1, h2 = d1 >= D_LOW and c1[0] > 0, d2 >= D_LOW and c2_[0] > 0
        v = "LOCAL HELPS" if (h1 and h2) else "READ-ACROSS NOT LABEL-SPECIFIC" if h1 else "NO GAIN"
        print(f"   READING: {v}" + ("" if gated else " (descriptive)"))
        return v

    v = summarize("PRIMARY (BROAD labels)", res["BROAD"], True)
    summarize("SECONDARY (STRICT labels)", res["STRICT"], False)
    print(f"\nPrimary reading (as declared): {v}")
    pd.DataFrame(res["BROAD"]).to_csv(R / "e141_series_table.csv", index=False)
    (R / "e141_result.json").write_text(json.dumps(dict(reading=v), default=float))


if __name__ == "__main__":
    main()
