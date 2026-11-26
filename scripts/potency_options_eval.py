#!/usr/bin/env python
"""
E94: three further ways to make the model rank potency (issue register item 1). Declared in docs/experiment_log.md BEFORE it is run; to be run AFTER E93 (potency_graded_eval.py) so the two are read together.
  PAIR        pairwise ranking within an assay: a linear model trained on within-assay pairs (feature difference -> which compound is more potent), so assay offsets and absolute levels drop out.
  PROPSTRUCT  property terms built in: a ridge on the 8 properties of B0 fitted to potency, then a ridge on Morgan counts fitted to what the property model leaves over. PROPCH (property stage alone) is its baseline.
  MULTI       multi-task: one ridge trained on ChEMBL centred pEC50 (weight 1) plus dev-HTS graded tiers (weight 0.05 per row); the HTS rows share the same features and weights.
Evaluation: the E87 ChEMBL groups (assay with >= 6 non-dev compounds and pEC50 range >= 1.0), leave-one-document-out training for the ChEMBL part, per-assay Spearman rho, bootstrap over groups.
Baselines in the same run: BAG8 and B0 (HTS-trained, existing pipeline), RIDGE (E87 leave-one-document-out ridge on Morgan counts), PROPCH.
Usage: python scripts/potency_options_eval.py [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse
from itertools import combinations
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import RDLogger
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from analog_ranking_suite import MIN_GROUP, MIN_GROUPS, MIN_RANGE, build_scorer, counts_fp, load_chembl, mean_boot
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from potency_graded_eval import assign_tier, canon, load_screen
from transfer_chembl_test import SEED

RDLogger.DisableLog("rdApp.*")
OPTIONS = ["PAIR", "PROPSTRUCT", "MULTI"]
BASE = ["BAG8", "B0", "RIDGE", "PROPCH"]
SENS = ["MULTI_w01", "MULTI_w20"]
ALL = OPTIONS + BASE + SENS
PAIR_MIN_DELTA, PAIR_C = 0.3, 0.05
RIDGE_ALPHA, PROP_ALPHA = 10.0, 1.0
W_HTS = {"MULTI": 0.05, "MULTI_w01": 0.01, "MULTI_w20": 0.20}


def spear(y, p):
    return float(spearmanr(y, p)[0]) if np.std(p) > 0 and np.std(y) > 0 else 0.0


def hts_rows(R, P_, ext, workers, quick, rng):
    """dev-HTS graded rows (tiers as in E93) with log1p Morgan counts; all confirmed/unconfirmed actives plus a random inactive sample"""
    raw, smi_col = load_screen(ext)
    sp = pd.read_csv(P_ / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    cidc = [c for c in dev.columns if c.lower() in ("cid", "pubchem_cid")]
    if cidc:
        dev["cid"] = pd.to_numeric(dev[cidc[0]], errors="coerce")
    else:
        with Pool(workers) as pool:
            cs = pool.map(canon, list(raw[smi_col]), chunksize=2000)
        mp = {}
        for c, i in zip(cs, raw["cid"]):
            if c and c not in mp:
                mp[c] = i
        dev["cid"] = [mp.get(canon(s)) if isinstance(s, str) else None for s in dev["smiles_std"]]
    match = float(dev["cid"].notna().mean())
    print(f"dev rows matched to a screen compound: {100 * match:.1f} %")
    if match < 0.90:
        raise SystemExit("match rate < 90 %: stop (declared gate)")
    dev = dev.dropna(subset=["cid"]).reset_index(drop=True)
    dev["cid"] = dev["cid"].astype(int)
    tier_all, _ = assign_tier(raw, set(dev["cid"]))
    dev["tier"] = dev["cid"].map(raw.assign(tier=tier_all).set_index("cid")["tier"]).fillna(-1).astype(int)
    dev = dev[dev["tier"] >= 0]
    pos = dev[dev["tier"] > 0]
    neg = dev[dev["tier"] == 0]
    neg = neg.sample(min(len(neg), 3000 if quick else 15000), random_state=SEED)
    h = pd.concat([pos, neg], ignore_index=True)
    print(f"HTS rows for multi-task: {len(h)} (tiers {h['tier'].value_counts().sort_index().to_dict()})")
    X = np.log1p(counts_fp(list(h["smiles_std"])))
    return X, h["tier"].to_numpy(float)


def pair_matrix(Xc, y, assays):
    rows, labs = [], []
    for a in np.unique(assays):
        ix = np.where(assays == a)[0]
        for i, j in combinations(ix, 2):
            if abs(y[i] - y[j]) >= PAIR_MIN_DELTA:
                dx = Xc[i] - Xc[j]
                s = 1 if y[i] > y[j] else 0
                rows += [dx, -dx]
                labs += [s, 1 - s]
    return (np.array(rows, np.float32), np.array(labs)) if rows else (None, None)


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

    d = load_chembl(R)
    scorer, devset = build_scorer(R, P_, a.workers, a.quick)
    d["centred"] = d["pEC50"] - d.groupby("assay_chembl_id")["pEC50"].transform("mean")
    d["in_dev"] = d["std"].isin(devset)
    cnt = d.groupby("assay_chembl_id")["molecule_chembl_id"].nunique()
    d = d[d["assay_chembl_id"].map(cnt) >= 3].reset_index(drop=True)
    ev = d[~d["in_dev"]]
    g = ev.groupby("assay_chembl_id").agg(n=("pEC50", "size"), rng=("pEC50", lambda s: s.max() - s.min()), doc=("document_chembl_id", "first")).reset_index()
    g = g[(g["n"] >= MIN_GROUP) & (g["rng"] >= MIN_RANGE)]
    print(f"ChEMBL potency groups: {len(g)} in {g['doc'].nunique()} documents")
    if len(g) == 0:
        raise SystemExit("no evaluation group")
    uniq = sorted(set(ev[ev["assay_chembl_id"].isin(g["assay_chembl_id"])]["std"]))
    S = scorer(uniq)
    sc = {k: dict(zip(uniq, v)) for k, v in S.items()}
    Xh, th = hts_rows(R, P_, ext, a.workers, a.quick, rng)
    th_z = (th - th.mean()) / th.std()
    Xc_all = np.log1p(counts_fp(list(d["std"])))
    Pall = props(list(d["std"]))

    out = []
    for doc, gd in g.groupby("doc"):
        test_cmpd = set(d.loc[d["document_chembl_id"] == doc, "ik"])
        tr = d[(d["document_chembl_id"] != doc) & (~d["ik"].isin(test_cmpd))]
        ti = tr.index.to_numpy()
        Xc, y = Xc_all[ti], tr["centred"].to_numpy()
        scal = StandardScaler().fit(Pall[ti])
        Pt = scal.transform(Pall[ti])
        # models fitted once per held-out document
        ridge = Ridge(alpha=RIDGE_ALPHA).fit(Xc, y)
        prop = Ridge(alpha=PROP_ALPHA).fit(Pt, y)
        res_y = y - prop.predict(Pt)
        struct = Ridge(alpha=RIDGE_ALPHA).fit(Xc, res_y)
        Xp, yp = pair_matrix(Xc, y, tr["assay_chembl_id"].to_numpy())
        pair = LogisticRegression(C=PAIR_C, fit_intercept=False, max_iter=500).fit(Xp, yp) if Xp is not None else None
        yz = y / (y.std() if y.std() > 0 else 1.0)
        multi = {}
        for name, w in W_HTS.items():
            Xm = np.vstack([Xc, Xh])
            ym = np.concatenate([yz, th_z])
            wm = np.concatenate([np.ones(len(yz)), np.full(len(th_z), w)])
            multi[name] = Ridge(alpha=RIDGE_ALPHA).fit(Xm, ym, sample_weight=wm)
        for assay in gd["assay_chembl_id"]:
            e = ev[ev["assay_chembl_id"] == assay].drop_duplicates("std")
            ye = e["pEC50"].to_numpy()
            sm = list(e["std"])
            Xe = np.log1p(counts_fp(sm))
            Pe = scal.transform(props(sm))
            pred = {"PAIR": Xe @ pair.coef_.ravel() if pair is not None else np.zeros(len(sm)),
                    "PROPSTRUCT": prop.predict(Pe) + struct.predict(Xe), "PROPCH": prop.predict(Pe), "RIDGE": ridge.predict(Xe),
                    "BAG8": np.array([sc["BAG8"][s] for s in sm]), "B0": np.array([sc["B0"][s] for s in sm])}
            for name in W_HTS:
                pred[name] = multi[name].predict(Xe)
            row = {"assay": assay, "doc": doc, "n": len(ye)}
            for m in ALL:
                row[m] = spear(ye, pred[m])
            out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(R / "e94_potency_groups.csv", index=False)
    print("\nper-assay Spearman rho: assay n | " + " ".join(f"{m:>10s}" for m in ALL))
    for _, r in res.iterrows():
        print(f"   {r['assay']} {int(r['n']):3d} | " + " ".join(f"{r[m]:+10.2f}" for m in ALL))
    mean, ci, boots = mean_boot(res[ALL].to_numpy(), a.n_boot, rng)
    ix = {m: i for i, m in enumerate(ALL)}
    print(f"\nequal-weight mean rho over {len(res)} groups (bootstrap over groups)")
    for m in ALL:
        print(f"   {m:10s} {mean[ix[m]]:+.3f} [{ci[0][ix[m]]:+.3f}, {ci[1][ix[m]]:+.3f}]")
    best_base = max(BASE[1:], key=lambda m: mean[ix[m]])
    print(f"   strongest potency baseline in this run (B0, RIDGE, PROPCH): {best_base} {mean[ix[best_base]]:+.3f}")
    for m in OPTIONS:
        for ref in ("B0", "RIDGE", "PROPCH"):
            diff = boots[:, ix[m]] - boots[:, ix[ref]]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            print(f"   {m} - {ref}: {mean[ix[m]] - mean[ix[ref]]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    meets = {}
    for m in OPTIONS:
        meets[m] = len(res) >= MIN_GROUPS and mean[ix[m]] >= 0.30 and ci[0][ix[m]] > 0 and mean[ix[m]] >= mean[ix[best_base]] + 0.05
    print("\n== PRE-DECLARED READINGS (E94), descriptive; nothing adopted ==")
    print(f"   groups {len(res)} (need >= {MIN_GROUPS} for a verdict)")
    for m in OPTIONS:
        print(f"   {m:10s} mean rho >= 0.30, lower bound > 0 and >= strongest baseline + 0.05: {meets[m]}")
    print(f"   ANY option meets the bar (a lead needing replication, three options were tried): {any(meets.values())}")
    print("   sensitivity (no gate): MULTI with HTS weight 0.01 and 0.20 shown above.")


if __name__ == "__main__":
    main()
