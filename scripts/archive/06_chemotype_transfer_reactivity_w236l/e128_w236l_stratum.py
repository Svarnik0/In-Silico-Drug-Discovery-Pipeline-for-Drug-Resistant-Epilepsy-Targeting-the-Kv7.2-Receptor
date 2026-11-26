#!/usr/bin/env python
"""
E128 (declared in docs/experiment_log.md BEFORE it is run): does the HTS model rank W236L-RETAINED confirmed Kv7.2 hits (activity kept in the W236L mutant, i.e. not acting at the retigabine site) as well as W236L-LOST ones? A second possible blind spot besides issue 4.
Population (AID tables): primary active (2239) AND confirmed active (2287) AND NOT active in parental cells (2282) AND tested in the W236L patch clamp (2558). RETAINED = active in 2558; LOST = inactive in 2558. Removed: compounds in the dev HTS (by standardised SMILES), the sulfonylpyrimidine series (SMARTS of E121; its 12 members are all W236L-retained and would dominate the stratum), duplicates.
Score: BAG8 (8 bagged C2 models, default recipe, fitted on the dev HTS only), as E121. Reference: 3,000 random non-dev primary inactives (seed 2026).
Metric per group: AUC of the group versus the reference (hit-likeness). GAP = AUC(RETAINED) - AUC(LOST).
Cluster bootstrap (Butina 0.50 over the evaluated positives, 2,000 resamples of clusters) for the 95 % CI of GAP.
Reading (fixed now): GAP-PRESENT if GAP <= -0.10 AND the CI upper bound < 0; NO GAP if GAP >= -0.05; otherwise UNRESOLVED. Needs >= 15 RETAINED and >= 15 LOST evaluable compounds, else CANNOT BE RESOLVED.
Descriptive (not gated): C2 logit in place of BAG8; AUC RETAINED vs LOST directly.
Predictions: GAP-PRESENT ~35%; NO GAP ~45%; UNRESOLVED ~20%.
Declared limits: the retained stratum is small and may be dominated by a few chemotypes (cluster bootstrap accounts for this); W236L-retained does not by itself say 'second site'.
Usage: python scripts\\e128_w236l_stratum.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score

from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina
from e121_reactive_negatives import SERIES, lg
from pubchem_kcnq2_fetch import outcome, per_cid, table
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def auc(pos, ref):
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(ref))], np.r_[pos, ref])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-ref", type=int, default=3000)
    ap.add_argument("--n-boot", type=int, default=2000)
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
    raw["cid"] = raw["cid"].astype(int)
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    smi = raw.set_index("cid")[smi_col]
    o = {x: per_cid(table(x, ext)) for x in (2239, 2287, 2282, 2558)}
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    devset = set(dev["smiles_std"].dropna())

    def std(s):
        m = standardize(s) if isinstance(s, str) else None
        return Chem.MolToSmiles(m) if m is not None else None

    pop = [c for c in o[2239].index if o[2239][c] == "active" and o[2287].get(c) == "active" and o[2282].get(c) != "active" and c in o[2558].index and c in smi.index]
    print(f"confirmed, parental-clean, tested in 2558: {len(pop)}")
    rows, seen, n_ser, n_dev = [], set(), 0, 0
    for c in pop:
        s = smi[c]
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        if m.HasSubstructMatch(SERIES):
            n_ser += 1
            continue
        t = std(s)
        if t is None or t in seen:
            continue
        seen.add(t)
        if t in devset:
            n_dev += 1
            continue
        rows.append((c, t, o[2558][c] == "active"))
    g = pd.DataFrame(rows, columns=["cid", "std", "retained"])
    print(f"removed: series {n_ser}, in dev {n_dev}; evaluated {len(g)}: RETAINED {int(g['retained'].sum())}, LOST {int((~g['retained']).sum())}")
    if g["retained"].sum() < 15 or (~g["retained"]).sum() < 15:
        print("READING: CANNOT BE RESOLVED (fewer than 15 in a group)")
        return
    inact = raw[raw["out"] == "inactive"].sample(n=min(40000, int((raw["out"] == "inactive").sum())), random_state=SEED)
    ref = []
    for s in inact[smi_col]:
        t = std(s)
        if t is not None and t not in devset:
            ref.append(t)
        if len(ref) >= a.n_ref:
            break
    print(f"reference compounds: {len(ref)}")
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    feats = lambda smis: matrix(*compute_features(list(smis), a.workers), keep)
    Xg, Xr = feats(g["std"]), feats(ref)
    bag = fit_bag(X, y, par, n=3 if a.quick else 8)
    c2 = fit(X, y, par)
    sB_g, sB_r = bag_logit(bag, Xg), bag_logit(bag, Xr)
    sC_g, sC_r = lg(c2.predict_proba(Xg)[:, 1]), lg(c2.predict_proba(Xr)[:, 1])
    ret = g["retained"].to_numpy()
    lab, _ = butina(list(g["std"]), 0.5)
    ucl = np.unique(lab)
    print(f"Butina 0.50 clusters over the evaluated positives: {len(ucl)}")
    rng = np.random.default_rng(SEED)

    def gap(sg, sr, idx=None):
        m = np.ones(len(sg), bool) if idx is None else None
        if idx is None:
            pr, pl = sg[ret], sg[~ret]
        else:
            pr, pl = sg[idx][ret[idx]], sg[idx][~ret[idx]]
        if len(pr) < 2 or len(pl) < 2:
            return np.nan
        return auc(pr, sr) - auc(pl, sr)

    res = {}
    for name, sg, sr in (("BAG8", sB_g, sB_r), ("C2", sC_g, sC_r)):
        a_r, a_l = auc(sg[ret], sr), auc(sg[~ret], sr)
        d = a_r - a_l
        bs = []
        if name == "BAG8":
            for _ in range(a.n_boot):
                pick = rng.choice(ucl, size=len(ucl), replace=True)
                idx = np.concatenate([np.where(lab == c)[0] for c in pick])
                v = gap(sg, sr, idx)
                if not np.isnan(v):
                    bs.append(v)
            lo, hi = np.percentile(bs, [2.5, 97.5])
        direct = auc(sg[ret], sg[~ret])
        print(f"{name}: AUC RETAINED vs reference {a_r:.3f}; LOST vs reference {a_l:.3f}; GAP {d:+.3f}" + (f" [{lo:+.3f}, {hi:+.3f}]" if name == "BAG8" else " (descriptive)") + f"; RETAINED vs LOST directly {direct:.3f}")
        res[name] = dict(auc_retained=a_r, auc_lost=a_l, gap=d)
        if name == "BAG8":
            res[name].update(lo=lo, hi=hi)
    d, hi = res["BAG8"]["gap"], res["BAG8"]["hi"]
    reading = "GAP-PRESENT" if (d <= -0.10 and hi < 0) else "NO GAP" if d >= -0.05 else "UNRESOLVED"
    print(f"READING (as declared, BAG8): {reading}")
    g.assign(bag8=sB_g, c2=sC_g).to_csv(R / "e128_scores.csv", index=False)
    (R / "e128_result.json").write_text(json.dumps(dict(reading=reading, **res), indent=1, default=float))


if __name__ == "__main__":
    main()
