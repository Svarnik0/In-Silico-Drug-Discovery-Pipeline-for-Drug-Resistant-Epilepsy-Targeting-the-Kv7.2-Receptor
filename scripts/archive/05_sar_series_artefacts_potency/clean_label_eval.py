#!/usr/bin/env python
"""
E95: clean-label retraining. The dev HTS positives (476) include 189 parental-cell artefacts (E93). Does retraining BAG8 without them (V1) or with them as explicit negatives (V2) separate clean openers from artefacts better, without harming hit recognition or within-series ranking? Declared in docs/experiment_log.md BEFORE it is run.
V0 = BAG8 refitted here with the original dev labels (identical pipeline: frozen C2 parameters, 8 stratified bootstraps); V1 = artefact positives dropped from training; V2 = artefact positives relabelled 0. Only the labels differ.
Evaluation, non-dev only: (1) E78 groups P, H_art, R (AUC P vs H_art, P vs R; paired cluster bootstrap of differences); (2) within-series AUC on the screen series of E86/E89 (BROAD labels; series rebuilt here with dev excluded by CID), all qualifying series and alert-free series.
Usage: python scripts/clean_label_eval.py [--workers 8] [--n-boot 3000] [--quick]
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

from artefact_rules_eval import butina_labels
from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from potency_graded_eval import canon, load_screen
from screen_series_eval import MIN_A, MIN_I, MIN_SERIES, build_series
from screen_series_eval_e89 import alerts
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, matrix

RDLogger.DisableLog("rdApp.*")
MG = G.GetMorganGenerator(radius=2, fpSize=2048)
VARS = ["V0", "V1", "V2"]


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=3000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    rng = np.random.default_rng(SEED)

    raw, smi_col = load_screen(ext)
    sp = pd.read_csv(P_ / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    cidc = [c for c in dev.columns if c.lower() in ("cid", "pubchem_cid")]
    if not cidc:
        raise SystemExit("hts_split.csv has no CID column; E95 needs it (stop)")
    dev["cid"] = pd.to_numeric(dev[cidc[0]], errors="coerce")
    dev = dev.dropna(subset=["cid"]).reset_index(drop=True)
    dev["cid"] = dev["cid"].astype(int)
    devcids = set(dev["cid"])
    ydev = dev["label"].to_numpy().astype(int)
    art_dev = dev["cid"].map(raw.set_index("cid")["r82"]).eq("active").to_numpy()
    n_pos, n_art = int(ydev.sum()), int(((ydev == 1) & art_dev).sum())
    print(f"dev rows {len(dev)}; label-1 {n_pos}; of them parental-active (2282) {n_art} ({100 * n_art / max(n_pos, 1):.0f} %); parental-active labelled 0: {int(((ydev == 0) & art_dev).sum())}")
    y1, keep1 = ydev.copy(), ~((ydev == 1) & art_dev)
    y2 = ydev.copy()
    y2[(ydev == 1) & art_dev] = 0

    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    nb = 3 if a.quick else 8
    counts, desc = dev_features(dev, a.workers)
    kidx = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, kidx)
    print("fitting V0 (original labels), V1 (artefact positives dropped), V2 (artefact positives relabelled 0)")
    bags = {"V0": fit_bag(X, ydev, par, n=nb), "V1": fit_bag(X[keep1], y1[keep1], par, n=nb), "V2": fit_bag(X, y2, par, n=nb)}
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), ydev)

    def score(smiles):
        smiles = list(smiles)
        cc, dd = compute_features(smiles, a.workers)
        Xp = matrix(cc, dd, kidx)
        s = {v: bag_logit(bags[v], Xp) for v in VARS}
        s["B0"] = b0.decision_function(scal.transform(props(smiles)))
        return s

    # ------------------------------------------------------------------ 1. E78 groups
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "H_art", "R"])].reset_index(drop=True)
    S = score(s78["smi"])
    for k, v in S.items():
        s78[k] = v
    mols = [Chem.MolFromSmiles(x) for x in s78["smi"]]
    lab = butina_labels(mols)
    cl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in cl}
    grp = s78["group"].to_numpy()
    M2 = VARS + ["B0"]

    def aucs(ix):
        o = {}
        for m in M2:
            for name, g1, g0 in (("PvsH", "P", "H_art"), ("PvsR", "P", "R")):
                sel = ix[np.isin(grp[ix], [g1, g0])]
                o[(name, m)] = auc((grp[sel] == g1).astype(int), s78[m].to_numpy(float)[sel])
        return o

    pt = aucs(np.arange(len(s78)))
    bs = []
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(cl, len(cl))])
        bs.append(aucs(ix))
    print(f"\n== 1. non-dev E78 groups: P {int((grp == 'P').sum())}, H_art {int((grp == 'H_art').sum())}, R {int((grp == 'R').sum())} (cluster bootstrap, Butina 0.50)")
    for name in ("PvsH", "PvsR"):
        for m in M2:
            arr = np.array([b[(name, m)] for b in bs])
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            print(f"   {'P vs H_art' if name == 'PvsH' else 'P vs R    '} {m:3s} {pt[(name, m)]:.3f} [{lo:.3f}, {hi:.3f}]")
    d1 = {}
    for v in ("V1", "V2"):
        for name in ("PvsH", "PvsR"):
            arr = np.array([b[(name, v)] - b[(name, "V0")] for b in bs])
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            d1[(v, name)] = (pt[(name, v)] - pt[(name, "V0")], lo, hi)
            print(f"   {v} - V0, {'P vs H_art' if name == 'PvsH' else 'P vs R'}: {d1[(v, name)][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # ------------------------------------------------------------------ 2. within-series
    print("\n== 2. within-series ranking on the screen series (BROAD labels, dev excluded by CID)")
    prim_act = raw["out"].eq("active").to_numpy()
    prim_in = raw["out"].eq("inactive").to_numpy()
    art = raw["r82"].eq("active").to_numpy()
    conf = prim_act & raw["r87"].eq("active").to_numpy() & ~art
    unret = prim_act & raw["r87"].isna().to_numpy()
    in_dev = raw["cid"].isin(devcids).to_numpy()
    mol_raw = [Chem.MolFromSmiles(x) if isinstance(x, str) else None for x in raw[smi_col]]
    ok = np.array([m is not None for m in mol_raw])
    fps = [MG.GetFingerprint(m) if m is not None else DataStructs.ExplicitBitVect(2048) for m in mol_raw]
    usable = ok & ~in_dev & (prim_in | conf | unret)
    broad_act = np.where(usable & (conf | unret))[0]
    print(f"non-dev usable {int(usable.sum())}; non-dev BROAD actives {len(broad_act)}")
    series = build_series(fps, broad_act)
    rows = []
    for k, (members, near) in enumerate(series):
        idx = np.array([i for i in near if usable[i]])
        if len(idx) == 0:
            continue
        is_a = conf[idx] | unret[idx]
        keep = is_a | prim_in[idx]
        na, ni = int(is_a.sum()), int((~is_a & prim_in[idx]).sum())
        if na >= MIN_A and ni >= MIN_I:
            rows.append((k, idx[keep], is_a[keep].astype(int)))
    print(f"qualifying series (>= {MIN_A} actives, >= {MIN_I} inactives): {len(rows)} (E86 had 35)")
    res = []
    for k, idx, y in rows:
        sm = []
        for i in idx:
            try:
                m = standardize(raw.loc[i, smi_col])
                sm.append(Chem.MolToSmiles(m) if m is not None else None)
            except Exception:
                sm.append(None)
        okm = np.array([s is not None for s in sm])
        if okm.sum() < 8 or y[okm].sum() < MIN_A:
            continue
        Sx = score([s for s in sm if s])
        yy = y[okm]
        al = [alerts(raw.loc[i, smi_col]) for i in idx[okm]]
        fa = float(np.mean([bool(al[j]) for j in range(len(yy)) if yy[j] == 1]))
        r = {"series": k, "n": int(okm.sum()), "alert_frac": fa}
        for m in M2:
            r[m] = auc(yy, Sx[m])
        res.append(r)
    tab = pd.DataFrame(res)
    tab.to_csv(R / "e95_series_table.csv", index=False)
    g2 = {}
    if len(tab) >= MIN_SERIES:
        for name, sub in (("all qualifying series", tab), ("alert-free series", tab[tab["alert_frac"] < 0.5])):
            if len(sub) < 3:
                continue
            arr = sub[M2].to_numpy(float)
            idxb = rng.integers(0, len(arr), (a.n_boot, len(arr)))
            boots = np.nanmean(arr[idxb], axis=1)
            mean = np.nanmean(arr, axis=0)
            ci = np.percentile(boots, [2.5, 97.5], axis=0)
            print(f"   {name} ({len(sub)}): " + "  ".join(f"{m} {mean[i]:.3f} [{ci[0][i]:.3f}, {ci[1][i]:.3f}]" for i, m in enumerate(M2)))
            for v in ("V1", "V2"):
                dd = boots[:, M2.index(v)] - boots[:, 0]
                lo, hi = np.percentile(dd, [2.5, 97.5])
                g2[(name, v)] = (mean[M2.index(v)] - mean[0], lo, hi)
                print(f"      {v} - V0: {g2[(name, v)][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    else:
        print(f"   only {len(tab)} qualifying series (< {MIN_SERIES}): descriptive, no verdict")

    # ------------------------------------------------------------------ readings
    print("\n== PRE-DECLARED READINGS (E95), descriptive; nothing adopted ==")
    for v in ("V1", "V2"):
        g1 = d1[(v, "PvsH")][0] >= 0.02 and d1[(v, "PvsH")][1] > 0
        g2a = d1[(v, "PvsR")][0] >= -0.01
        g2b = g2.get(("all qualifying series", v), (np.nan,))[0] >= -0.01
        print(f"   {v}: G1 P vs H_art gain >= +0.02 with paired lower bound > 0: {g1} ({d1[(v, 'PvsH')][0]:+.3f}); G2 no harm: P vs R >= -0.01 {g2a} ({d1[(v, 'PvsR')][0]:+.3f}), within-series mean >= -0.01 {g2b} ({g2.get(('all qualifying series', v), (np.nan,))[0]:+.3f})  ->  OVERALL {g1 and g2a and g2b}")


if __name__ == "__main__":
    main()
