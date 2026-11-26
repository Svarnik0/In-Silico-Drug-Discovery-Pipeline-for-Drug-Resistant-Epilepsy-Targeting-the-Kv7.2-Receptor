#!/usr/bin/env python
"""
E89 (stratified rerun of E86; declared in docs/experiment_log.md BEFORE it is run). Same series, labels and models as E86; adds per-series alert flags and strata. See E89 declaration.
E86: within-series ranking on series mined from the PubChem KCNQ2 screen itself (AID 2239 with retests 2287/2282), the chemotype-expansion of E85a.
Declared in docs/experiment_log.md BEFORE it is run. A series = a Butina-0.50 cluster of non-dev actives plus every screen compound with Tanimoto >= 0.50 (Morgan2, 2048 bits) to any member of that cluster; members in the dev HTS are removed. Labels: ACTIVE = confirmed clean (2287 active, 2282 not active) or primary-active and never retested; INACTIVE = primary inactive; known artefacts (2282 active) and failed retests (2287 inactive) are excluded. STRICT variant: ACTIVE = confirmed clean only.
Models fitted on the dev HTS only (BAG8, C2, B0, NN to dev positives). Also writes reports/e86_unretested_actives.csv (data table for shortlist building, no gate).
Usage: python scripts/screen_series_eval.py [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from rdkit.ML.Cluster import Butina
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from pubchem_kcnq2_fetch import outcome, per_cid, table
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
MODELS = ["BAG8", "C2", "B0", "NN"]
MG = G.GetMorganGenerator(radius=2, fpSize=2048)
MIN_A, MIN_I, MIN_SERIES = 3, 5, 8
ALERT_SMARTS = {"thiocarbonyl": "[#6]=[SX1]", "hydrazone_azine": "[CX3]=[NX2][NX3,NX2]", "schiff_base": "[CX3;!R]=[NX2;!R][c,C]", "acyl_hydrazone": "C(=O)N[NX2]=C"}
ALERT_PATS = {k: Chem.MolFromSmarts(v) for k, v in ALERT_SMARTS.items()}
_p = FilterCatalogParams(); _p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
PAINS = FilterCatalog(_p)


def alerts(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return ""
    hit = [k for k, p in ALERT_PATS.items() if m.HasSubstructMatch(p)]
    if PAINS.HasMatch(m):
        hit.append("PAINS")
    return ";".join(hit)


def build_series(fps, act_idx, thr=0.5):
    """cluster the actives (Butina, similarity >= thr), then collect all library compounds within thr of any cluster member"""
    f = [fps[i] for i in act_idx]
    d = [1 - x for i in range(1, len(f)) for x in DataStructs.BulkTanimotoSimilarity(f[i], f[:i])]
    cl = Butina.ClusterData(d, len(f), 1 - thr, isDistData=True)
    series = []
    for c in cl:
        members = set(act_idx[j] for j in c)
        near = np.zeros(len(fps), bool)
        for j in c:
            near |= np.array(DataStructs.BulkTanimotoSimilarity(f[j], fps)) >= thr
        series.append((sorted(members), np.where(near)[0]))
    return series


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
    rows = []
    for k, (act_members, near) in enumerate(series):
        idx = np.array([i for i in near if usable[i]])
        if len(idx) == 0:
            continue
        for variant in ("BROAD", "STRICT"):
            is_a = conf[idx] | (unret[idx] if variant == "BROAD" else False)
            na, ni = int(is_a.sum()), int((~is_a & prim_in[idx]).sum())
            keep_idx = idx[is_a | prim_in[idx]]
            if na >= MIN_A and ni >= MIN_I:
                rows.append((k, variant, keep_idx, is_a[is_a | prim_in[idx]]))
    print(f"qualifying series (>= {MIN_A} actives and >= {MIN_I} inactives): BROAD {sum(r[1] == 'BROAD' for r in rows)}, STRICT {sum(r[1] == 'STRICT' for r in rows)}")
    res = {"BROAD": [], "STRICT": []}
    print("\nseries variant   n  A  I   NNdev(median)  AUC BAG8 / C2 / B0 / NN")
    for k, variant, idx, y in rows:
        y = y.astype(int)
        S = score(idx)
        r = {m: auc(y, S[m]) for m in MODELS}
        al = [alerts(raw.loc[i, smi_col]) for i in idx]
        fa = float(np.mean([bool(al[j]) for j in range(len(idx)) if y[j] == 1]))
        r["alert_frac_act"] = fa
        r["alert_any_act"] = any(bool(al[j]) for j in range(len(idx)) if y[j] == 1)
        r["alert_types"] = ";".join(sorted({t for j in range(len(idx)) if y[j] == 1 for t in al[j].split(";") if t}))
        r["k"], r["n"], r["nn_med"], r["frac_nn50"] = k, len(idx), float(np.median(S["NN"])), float((S["NN"] >= 0.5).mean())
        res[variant].append(r)
        print(f"  {k:4d} {variant:6s} {len(idx):4d} {int(y.sum()):2d} {int((1 - y).sum()):3d}   {r['nn_med']:.2f}   {r['BAG8']:.3f} / {r['C2']:.3f} / {r['B0']:.3f} / {r['NN']:.3f}   e.g. {raw.loc[idx[np.argmax(y)], smi_col][:70]}")

    def summarize(name, rs):
        if len(rs) < MIN_SERIES:
            print(f"\n{name}: only {len(rs)} qualifying series (< {MIN_SERIES}): descriptive, no verdict")
            return None
        mean = {m: float(np.mean([r[m] for r in rs])) for m in MODELS}
        boots = {m: [] for m in MODELS}
        for _ in range(a.n_boot):
            ix = rng.choice(len(rs), len(rs))
            for m in MODELS:
                boots[m].append(np.mean([rs[i][m] for i in ix]))
        ci = {m: np.percentile(boots[m], [2.5, 97.5]) for m in MODELS}
        dB = np.percentile(np.array(boots["BAG8"]) - np.array(boots["B0"]), [2.5, 97.5])
        dN = np.percentile(np.array(boots["BAG8"]) - np.array(boots["NN"]), [2.5, 97.5])
        print(f"\n{name}: {len(rs)} series, equal-weight mean AUC (bootstrap over series)")
        for m in MODELS:
            print(f"   {m:5s} {mean[m]:.3f} [{ci[m][0]:.3f}, {ci[m][1]:.3f}]")
        print(f"   BAG8 - B0 {mean['BAG8'] - mean['B0']:+.3f} [{dB[0]:+.3f}, {dB[1]:+.3f}]   BAG8 - NN {mean['BAG8'] - mean['NN']:+.3f} [{dN[0]:+.3f}, {dN[1]:+.3f}]")
        ranks = mean["BAG8"] >= 0.65 and ci["BAG8"][0] > 0.5
        beyond = mean["BAG8"] - mean["B0"] >= 0.05 and mean["BAG8"] - mean["NN"] >= 0.05
        v = "ranks within series, beyond baselines" if ranks and beyond else ("ranks, but not beyond baselines" if ranks else "not shown")
        print(f"   DECLARED READING: {v}")
        return v

    pd.DataFrame([{k: v for k, v in r.items()} | {"variant": "BROAD"} for r in res["BROAD"]] + [{k: v for k, v in r.items()} | {"variant": "STRICT"} for r in res["STRICT"]]).to_csv(R / "e89_series_table.csv", index=False)
    print("wrote reports/e89_series_table.csv")
    v1 = summarize("PRIMARY (BROAD labels, all qualifying series)", res["BROAD"])
    summarize("SECONDARY A (BROAD, series with < 50 % of members at NN >= 0.5 to dev positives)", [r for r in res["BROAD"] if r["frac_nn50"] < 0.5])
    B = res["BROAD"]
    prone = [r for r in B if r["alert_frac_act"] >= 0.5]
    free = [r for r in B if r["alert_frac_act"] < 0.5]
    print(f"\n=== E89 strata (BROAD; alert-prone = >= 50 % of a series' actives carry an alert): prone {len(prone)}, alert-free {len(free)} ===")
    e89_free = summarize("E89 PRIMARY: alert-free series (BROAD)", free)
    summarize("E89 alert-prone series (BROAD, descriptive)", prone)
    free_any = [r for r in B if not r["alert_any_act"]]
    summarize("E89 SENSITIVITY: series where NO active has an alert (BROAD)", free_any)
    summarize("E89 SENSITIVITY: alert-free AND memory-controlled (frac NN>=0.5 < 0.5)", [r for r in free if r["frac_nn50"] < 0.5])
    if free and prone:
        for m in ("BAG8", "B0"):
            print(f"   mean {m}: alert-free {np.mean([r[m] for r in free]):.3f} vs alert-prone {np.mean([r[m] for r in prone]):.3f}")
    summarize("SECONDARY B (STRICT labels: confirmed clean only)", res["STRICT"])

    # data table for shortlist building (no gate)
    ur = np.where(usable & unret)[0]
    if len(ur):
        S = score(ur)
        t = pd.DataFrame({"cid": raw.loc[ur, "cid"].values, "smiles": raw.loc[ur, smi_col].values, "BAG8": S["BAG8"], "NN_dev": S["NN"]})
        t.sort_values("BAG8", ascending=False).to_csv(R / "e86_unretested_actives.csv", index=False)
        print(f"\nwrote reports/e86_unretested_actives.csv ({len(t)} never-retested non-dev primary actives)")
    print(f"\nE86 primary reading: {v1}; E89 primary (alert-free) reading: {e89_free}")


if __name__ == "__main__":
    main()
