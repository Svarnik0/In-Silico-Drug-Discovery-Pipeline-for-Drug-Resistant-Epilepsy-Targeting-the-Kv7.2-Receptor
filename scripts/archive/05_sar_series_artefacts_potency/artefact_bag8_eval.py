#!/usr/bin/env python
"""
E92: is the dev-trained BAG8 score (C2, B0, NN for comparison) a usable signal for recognising parental-cell artefacts (H_art) among retested hits, beyond properties and beyond simple activity strength? Declared in docs/experiment_log.md BEFORE it is run.
Uses the E78 scores (non-dev compounds; nothing is trained here except small logistic stacks under cluster-grouped CV) and the primary-screen columns of AID 2239. Same compounds as E91, so the replication is split-sample, not new data.
Usage: python scripts/artefact_bag8_eval.py [--n-boot 3000]
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score

from artefact_rules_eval import SEED, butina_labels, feats
from artefact_signals_eval import cv_logit
from common import DIRS, ensure_directories
from pubchem_kcnq2_fetch import find_file

RDLogger.DisableLog("rdApp.*")
MODELS = ["BAG8", "C2", "B0", "NN"]
GATE = 0.612


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def boot_ci(fn, lab, n, rng):
    cl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in cl}
    out = []
    for _ in range(n):
        ix = np.concatenate([mem[c] for c in rng.choice(cl, len(cl))])
        v = fn(ix)
        if not np.isnan(v):
            out.append(v)
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=3000)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    s = pd.read_csv(R / "e78_scores.csv")
    s = s[s["group"].isin(["P", "H_art"])].reset_index(drop=True)
    mols = [Chem.MolFromSmiles(x) for x in s["smi"]]
    ok = np.array([m is not None for m in mols])
    s, mols = s[ok].reset_index(drop=True), [m for m in mols if m is not None]
    y = (s["group"] == "H_art").astype(int).to_numpy()          # 1 = artefact; models score 'hit-likeness', so the artefact score is minus the model score
    lab = butina_labels(mols)
    rng = np.random.default_rng(SEED)
    print(f"non-dev P {int((1 - y).sum())}, H_art {int(y.sum())}, Butina-0.50 clusters {len(np.unique(lab))}; gate AUC >= {GATE} with lower bound > 0.5")

    # ---- G1: AUC of -score for artefact (= P as positive), with halves
    print("\n== G1: P vs H_art, AUC with P as positive (cluster bootstrap)")
    for m in MODELS:
        v = s[m].to_numpy(float)
        A = auc(1 - y, v)
        lo, hi = boot_ci(lambda ix, v=v: auc(1 - y[ix], v[ix]), lab, a.n_boot, rng)
        print(f"   {m:5s} {A:.3f} [{lo:.3f}, {hi:.3f}]{'   <- primary' if m == 'BAG8' else ''}")
    v = s["BAG8"].to_numpy(float)
    A1 = auc(1 - y, v)
    lo1, _ = boot_ci(lambda ix: auc(1 - y[ix], v[ix]), lab, a.n_boot, rng)
    cl = np.unique(lab)
    both = []
    mins = []
    for r in range(20):
        rr = np.random.default_rng(SEED + 500 + r)
        perm = rr.permutation(cl)
        h = set(perm[: len(cl) // 2])
        in_h = np.array([c in h for c in lab])
        aa = [auc(1 - y[in_h], v[in_h]), auc(1 - y[~in_h], v[~in_h])]
        both.append(min(aa) > 0.55)
        mins.append(min(aa))
    frac = float(np.mean(both))
    print(f"   split-sample: 20 random cluster-disjoint halvings; BAG8 AUC > 0.55 in both halves in {int(sum(both))}/20 splits (worst half per split: median {np.median(mins):.3f}, minimum {min(mins):.3f})")

    # ---- G2: increment over properties
    print("\n== G2: increment over properties (13 descriptors), cluster-grouped CV logistic stacks")
    F = pd.DataFrame([feats(m) for m in mols]).to_numpy(float)
    o_p = cv_logit(F, y, lab)
    o_s = cv_logit(np.hstack([F, v[:, None]]), y, lab)
    Ap, As = auc(y, o_p), auc(y, o_s)
    d_lo, d_hi = boot_ci(lambda ix: auc(y[ix], o_s[ix]) - auc(y[ix], o_p[ix]), lab, a.n_boot, rng)
    print(f"   properties only {Ap:.3f}; properties + BAG8 {As:.3f}; increment {As - Ap:+.3f} [{d_lo:+.3f}, {d_hi:+.3f}]")

    # ---- G3: control for activity strength with the primary-screen columns (both groups are primary actives, so not selected on)
    print("\n== G3: is it just activity strength? primary-screen (AID 2239) columns as the strength control")
    f = find_file(2239, ext)
    d = pd.read_csv(f, low_memory=False)
    cc = [c for c in d.columns if c.upper() == "PUBCHEM_CID"][0]
    d["cid"] = pd.to_numeric(d[cc], errors="coerce")
    d = d.dropna(subset=["cid"]).drop_duplicates("cid")
    d["cid"] = d["cid"].astype(int)
    num = [c for c in d.columns if c not in (cc, "cid") and not re.search(r"(^|_)(SID|CID|RESULT_TAG|EXT_DATASOURCE|SMILES)", c.upper())]
    d[num] = d[num].apply(pd.to_numeric, errors="coerce")
    num = [c for c in num if d[c].notna().sum() > 50 and d[c].nunique() > 3]
    strength = [c for c in num if c.upper() == "PUBCHEM_ACTIVITY_SCORE" or "ratio" in c.lower()]
    print("   strength columns used:", strength)
    S = pd.DataFrame({c: s["cid"].astype(int).map(d.set_index("cid")[c]) for c in strength})
    okS = S.notna().all(axis=1).to_numpy()
    print(f"   compounds with all strength columns: {int(okS.sum())}/{len(s)}")
    Xs = S[okS].to_numpy(float)
    ys, ls, vs = y[okS], lab[okS], v[okS]
    o_a = cv_logit(Xs, ys, ls)
    o_b = cv_logit(np.hstack([Xs, vs[:, None]]), ys, ls)
    Aa, Ab = auc(ys, o_a), auc(ys, o_b)
    g_lo, g_hi = boot_ci(lambda ix: auc(ys[ix], o_b[ix]) - auc(ys[ix], o_a[ix]), ls, a.n_boot, rng)
    print(f"   strength columns only {Aa:.3f}; strength + BAG8 {Ab:.3f}; increment {Ab - Aa:+.3f} [{g_lo:+.3f}, {g_hi:+.3f}]")
    sc = S[okS][strength[0]].to_numpy(float)
    q = np.quantile(sc, [1 / 3, 2 / 3])
    terc = np.digitize(sc, q)
    w, tot = 0.0, 0
    for t in range(3):
        m = terc == t
        n1, n0 = int((1 - ys[m]).sum()), int(ys[m].sum())
        at = auc(1 - ys[m], vs[m]) if min(n1, n0) >= 10 else np.nan
        print(f"   tertile {t + 1} of {strength[0]}: n {int(m.sum())}, P {n1}, H_art {n0}, BAG8 AUC {at:.3f}")
        if not np.isnan(at):
            w += at * m.sum()
            tot += m.sum()
    Aw = w / tot if tot else np.nan
    print(f"   within-tertile weighted mean AUC {Aw:.3f}")

    # ---- operating point (descriptive)
    thr = np.percentile(v[y == 0], 10)           # keep 90 % of P (P have higher BAG8)
    kept_P = float((v[y == 0] >= thr).mean())
    removed = float((v[y == 1] < thr).mean())
    share_before = float(y.mean())
    share_after = float(((v >= thr) & (y == 1)).sum() / max(1, (v >= thr).sum()))
    print(f"\n== descriptive operating point: BAG8 threshold keeping {100 * kept_P:.0f} % of P removes {100 * removed:.0f} % of H_art; artefact share among retained {100 * share_before:.0f} % -> {100 * share_after:.0f} %")

    r1 = A1 >= GATE and lo1 > 0.5
    r1b = frac >= 0.8
    r2 = (As - max(Ap, 0.5)) >= 0.05
    r3 = (Ab - max(Aa, 0.5)) >= 0.03 and Aw >= 0.58
    print("\n== PRE-DECLARED READINGS (E92), descriptive; nothing adopted ==")
    print(f"   G1  BAG8 P vs H_art AUC >= {GATE} with lower bound > 0.5: {r1}  ({A1:.3f}, lower {lo1:.3f})")
    print(f"   G1b both halves > 0.55 in >= 80 % of 20 cluster-disjoint halvings: {r1b}  ({int(sum(both))}/20)")
    print(f"   G2  increment over properties-only (baseline floored at 0.5) >= 0.05: {r2}  ({As - max(Ap, 0.5):+.3f})")
    print(f"   G3  not just activity strength (increment over strength columns, baseline floored at 0.5, >= 0.03 AND within-tertile weighted AUC >= 0.58): {r3}  ({Ab - max(Aa, 0.5):+.3f}; {Aw:.3f})")
    print(f"   OVERALL 'BAG8 is an artefact-recognition signal': {r1 and r1b and r2 and r3}")
    s.assign(y_art=y, oof_props=o_p, oof_props_bag8=o_s).to_csv(R / "e92_scores.csv", index=False)


if __name__ == "__main__":
    main()
