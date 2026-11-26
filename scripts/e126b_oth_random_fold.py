#!/usr/bin/env python
"""
E126b (declared in docs/experiment_log.md BEFORE it is run): follow-up to E126, whose 2-fold Butina split was degenerate (the 28 other-amide compounds form ~1 cluster). Question: if some other-amide analogues are added as negatives, are their within-library siblings pushed down, beyond what ANY extra negatives would do?
Design: the 28 OTH compounds (as E126), 4-fold RANDOM split repeated 5 times (seeds SEED+k). Per fold, C2 is refitted on dev + the 3 other folds' OTH compounds; held-out OTH compounds and the reference are re-scored with the refitted model (paired percentile drop vs baseline C2). CONTROL: same procedure, but the extra negatives are the same number of random primary-inactive compounds (taken from beyond the reference set).
H1b: mean over repeats of the median paired percentile drop of held-out OTH >= 0.15.
H1c: that drop minus the CONTROL drop >= 0.10.
H2-H4 (dev OOF cost, P guard, share below 5th percentile) are CARRIED from E126 (same training set for a final refit: dev + all 28 OTH): H2 +0.0043, H3 +0.0003, H4 +0.000, all met; they are not recomputed.
ADOPT (as a within-library handling: add these 28 inactives as extra negatives in the next final refit) only if H1b and H1c. Not adopted otherwise.
Declared limits: random folds within one library measure how well the model learns "this library's analogues are negative"; they say nothing about other-amide compounds from other libraries, and one library is what we have.
Predictions: H1b ~75%; H1c ~65%; adoption ~55%.
Usage: python scripts\\e126b_oth_random_fold.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from chem_utils import standardize
from chembl_variant_eval import vstack
from common import DIRS, ensure_directories
from e121_reactive_negatives import PYR, SERIES, TDA, lg, pct_in
from pubchem_kcnq2_fetch import outcome, table
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-ref", type=int, default=3000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R, P = DIRS["reports"], DIRS["processed"]
    ext = R.parent / "data" / "external" / "pubchem"
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    raw = table(2239, ext)
    raw["out"] = outcome(raw)
    raw["cid"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["cid"]).drop_duplicates("cid")
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    devset = set(dev["smiles_std"].dropna())

    def std(s):
        m = standardize(s) if isinstance(s, str) else None
        return Chem.MolToSmiles(m) if m is not None else None

    oth = []
    for s, o in zip(raw[smi_col], raw["out"]):
        if o == "inactive" and isinstance(s, str) and "S" in s:
            m = Chem.MolFromSmiles(s)
            if m is not None and m.HasSubstructMatch(SERIES) and not m.HasSubstructMatch(TDA):
                t = std(s)
                if t is not None and t not in devset:
                    oth.append(t)
    oth = sorted(set(oth))
    print(f"OTH inactive, non-dev: {len(oth)}")
    if len(oth) < 20:
        print("fewer than 20: CANNOT BE RESOLVED")
        return
    inact = raw[raw["out"] == "inactive"].sample(n=min(40000, int((raw["out"] == "inactive").sum())), random_state=SEED)
    ref, ctl = [], []
    for s in inact[smi_col]:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None or m.HasSubstructMatch(PYR):
            continue
        t = std(s)
        if t is None or t in devset:
            continue
        (ref if len(ref) < a.n_ref else ctl).append(t)
        if len(ctl) >= 200:
            break
    print(f"reference {len(ref)}; control pool {len(ctl)}")
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    feats = lambda smi: matrix(*compute_features(list(smi), a.workers), keep)
    Xg, Xr, Xc = feats(oth), feats(ref), feats(ctl)
    c2 = fit(X, y, par)
    sr0, sg0 = lg(c2.predict_proba(Xr)[:, 1]), lg(c2.predict_proba(Xg)[:, 1])
    pg0 = pct_in(sr0)(sg0)
    print(f"baseline C2: OTH median percentile {np.median(pg0):.3f}")
    reps = 1 if a.quick else 5
    d_oth, d_ctl = [], []
    for k in range(reps):
        rg = np.random.default_rng(SEED + k)
        fold = rg.permutation(len(oth)) % 4
        dd, dc = np.full(len(oth), np.nan), np.full(len(oth), np.nan)
        for f in range(4):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            m1 = fit(vstack(X, Xg[tr]), np.r_[y, np.zeros(len(tr), int)], par)
            dd[te] = pg0[te] - pct_in(lg(m1.predict_proba(Xr)[:, 1]))(lg(m1.predict_proba(Xg[te])[:, 1]))
            ci = rg.choice(len(ctl), size=len(tr), replace=False)
            m2 = fit(vstack(X, Xc[ci]), np.r_[y, np.zeros(len(tr), int)], par)
            dc[te] = pg0[te] - pct_in(lg(m2.predict_proba(Xr)[:, 1]))(lg(m2.predict_proba(Xg[te])[:, 1]))
        d_oth.append(float(np.median(dd)))
        d_ctl.append(float(np.median(dc)))
        print(f"  repeat {k}: median drop OTH negatives {d_oth[-1]:+.3f}; control random negatives {d_ctl[-1]:+.3f}")
    mo, mc = float(np.mean(d_oth)), float(np.mean(d_ctl))
    h1b, h1c = mo >= 0.15, (mo - mc) >= 0.10
    print(f"H1b mean median drop {mo:+.3f} (needs >= 0.15): {'MET' if h1b else 'NOT MET'}")
    print(f"H1c drop minus control {mo - mc:+.3f} (control {mc:+.3f}; needs >= 0.10): {'MET' if h1c else 'NOT MET'}")
    ok = h1b and h1c
    print("DECISION (as declared): " + ("ADOPT the 28 OTH inactives as extra negatives in the next final refit (H2-H4 carried from E126)" if ok else "not adopted"))
    (R / "e126b_result.json").write_text(json.dumps(dict(H1b=bool(h1b), H1c=bool(h1c), drop_oth=mo, drop_ctl=mc, adopt=bool(ok)), indent=1))


if __name__ == "__main__":
    main()
