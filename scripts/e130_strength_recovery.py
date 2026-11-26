#!/usr/bin/env python
"""
E130 (declared in docs/experiment_log.md BEFORE it is run): does the HTS model recover STRONG confirmed Kv7.2 hits better than WEAK confirmed hits? Evaluation only, nothing is trained beyond the existing models (BAG8 and C2 fitted on the dev HTS).
Population: non-dev clean confirmed openers (E78 group P rule: primary active in 2239, active in 2287, not active in parental 2282, not active in KCNQ1 2283 or W236L 2558), with a 2287 'Percentage' value; dev compounds removed by CID. Strength: STRONG = 2287 Percentage >= 29.2, WEAK below (29.2 is the dev-confirmed median of E93, fixed before this run; the script prints the median it recomputes). Reference: 3,000 random non-dev primary inactives (seed 2026).
Metrics: AUC of STRONG vs reference and of WEAK vs reference (BAG8); SG = AUC(STRONG) - AUC(WEAK); cluster bootstrap (Butina 0.50 over the evaluated positives, 2,000 resamples) for its 95 % CI. Descriptive: C2 in place of BAG8; Spearman of BAG8 with Percentage (E93 G2 gave +0.166 for BAG8); the strong share among the positives that fall in the top 1 % and top 5 % of the pooled (positives + reference) BAG8 ranking versus the strong share overall; the same with the sulfonylpyrimidine series removed.
Reading (fixed now): STRENGTH-SENSITIVE if SG >= +0.03 with CI lower bound > 0; INVERTED if SG <= -0.03 with CI upper bound < 0; otherwise NOT SHOWN. Needs >= 20 STRONG and >= 20 WEAK, else CANNOT BE RESOLVED.
Predictions: STRENGTH-SENSITIVE ~35%; NOT SHOWN ~55%; INVERTED ~10%.
Usage: python scripts\\e130_strength_recovery.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina
from e121_reactive_negatives import SERIES, lg
from potency_graded_eval import assign_tier, load_screen
from pubchem_kcnq2_fetch import per_cid, table
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
STRONG_CUT = 29.2


def setup(workers, quick):
    """shared by E130 and E131: screen table, dev split, non-dev P compounds with strength, reference, features"""
    R, P = DIRS["reports"], DIRS["processed"]
    ext = R.parent / "data" / "external" / "pubchem"
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if quick:
        par["iters"] = min(par["iters"], 30)
    raw, smi_col = load_screen(ext)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    cidc = [c for c in dev.columns if c.lower() in ("cid", "pubchem_cid")]
    if not cidc:
        raise SystemExit(f"hts_split.csv has no CID column: {list(dev.columns)}")
    dev["cid"] = pd.to_numeric(dev[cidc[0]], errors="coerce")
    dev = dev.dropna(subset=["cid"]).reset_index(drop=True)
    dev["cid"] = dev["cid"].astype(int)
    devcids = set(dev["cid"])
    devset = set(dev["smiles_std"].dropna())
    o83, o58 = per_cid(table(2283, ext)), per_cid(table(2558, ext))
    raw["r83"], raw["r58"] = raw["cid"].map(o83), raw["cid"].map(o58)
    return R, raw, smi_col, dev, devcids, devset, par


def std(s):
    m = standardize(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m is not None else None


def population(raw, smi_col, devcids, devset):
    conf = raw["out"].eq("active") & raw["r87"].eq("active") & ~raw["r82"].eq("active") & ~raw["r83"].eq("active") & ~raw["r58"].eq("active")
    p = raw[conf & ~raw["cid"].isin(devcids) & raw["pct87"].notna()].copy()
    p["std"] = [std(s) for s in p[smi_col]]
    p = p[p["std"].notna() & ~p["std"].isin(devset)].drop_duplicates("std").reset_index(drop=True)
    p["series"] = [bool(Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(SERIES)) for s in p[smi_col]]
    return p


def reference(raw, smi_col, devset, n):
    inact = raw[raw["out"] == "inactive"].sample(n=min(40000, int((raw["out"] == "inactive").sum())), random_state=SEED)
    ref = []
    for s in inact[smi_col]:
        t = std(s)
        if t is not None and t not in devset:
            ref.append(t)
        if len(ref) >= n:
            break
    return ref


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
    R, raw, smi_col, dev, devcids, devset, par = setup(a.workers, a.quick)
    _, med = assign_tier(raw, devcids)
    print(f"recomputed dev-confirmed median 2287 Percentage {med:.1f} (declared cut {STRONG_CUT})")
    p = population(raw, smi_col, devcids, devset)
    strong = (p["pct87"] >= STRONG_CUT).to_numpy()
    print(f"non-dev clean confirmed openers with a Percentage: {len(p)}; STRONG {int(strong.sum())}, WEAK {int((~strong).sum())}; series members {int(p['series'].sum())}")
    if strong.sum() < 20 or (~strong).sum() < 20:
        print("READING: CANNOT BE RESOLVED (fewer than 20 in a group)")
        return
    ref = reference(raw, smi_col, devset, a.n_ref)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    feats = lambda s: matrix(*compute_features(list(s), a.workers), keep)
    Xp, Xr = feats(p["std"]), feats(ref)
    bag = fit_bag(X, y, par, n=3 if a.quick else 8)
    c2 = fit(X, y, par)
    sets = {"BAG8": (bag_logit(bag, Xp), bag_logit(bag, Xr)), "C2": (lg(c2.predict_proba(Xp)[:, 1]), lg(c2.predict_proba(Xr)[:, 1]))}
    lab, _ = butina(list(p["std"]), 0.5)
    ucl = np.unique(lab)
    rng = np.random.default_rng(SEED)
    pct = p["pct87"].to_numpy(float)
    out = {}
    for name, (sp_, sr_) in sets.items():
        a_s, a_w = auc(sp_[strong], sr_), auc(sp_[~strong], sr_)
        sg = a_s - a_w
        line = f"{name}: AUC STRONG vs reference {a_s:.3f}; WEAK {a_w:.3f}; SG {sg:+.3f}"
        if name == "BAG8":
            bs = []
            for _ in range(a.n_boot):
                idx = np.concatenate([np.where(lab == c)[0] for c in rng.choice(ucl, size=len(ucl), replace=True)])
                s_, w_ = strong[idx], ~strong[idx]
                if s_.sum() >= 3 and w_.sum() >= 3:
                    bs.append(auc(sp_[idx][s_], sr_) - auc(sp_[idx][w_], sr_))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            line += f" [{lo:+.3f}, {hi:+.3f}]"
            out["lo"], out["hi"], out["sg"] = float(lo), float(hi), float(sg)
        rho = spearmanr(sp_, pct)[0]
        print(line + f"; Spearman with Percentage {rho:+.3f}")
    sp_, sr_ = sets["BAG8"]
    allv = np.r_[sp_, sr_]
    for top in (0.01, 0.05):
        thr = np.quantile(allv, 1 - top)
        inn = sp_ >= thr
        if inn.sum():
            print(f"  top {int(top * 100)} % of the pooled ranking: {int(inn.sum())} positives, strong share {strong[inn].mean():.2f} (overall strong share {strong.mean():.2f})")
    ns = ~p["series"].to_numpy()
    if (strong & ns).sum() >= 10 and (~strong & ns).sum() >= 10:
        print(f"  series removed: STRONG {int((strong & ns).sum())}, WEAK {int((~strong & ns).sum())}: SG {auc(sp_[strong & ns], sr_) - auc(sp_[~strong & ns], sr_):+.3f}; Spearman {spearmanr(sp_[ns], pct[ns])[0]:+.3f}")
    reading = "STRENGTH-SENSITIVE" if (out["sg"] >= 0.03 and out["lo"] > 0) else "INVERTED" if (out["sg"] <= -0.03 and out["hi"] < 0) else "NOT SHOWN"
    print(f"READING (as declared, BAG8): {reading}")
    p.assign(bag8=sp_, strong=strong).drop(columns=[c for c in p.columns if c == smi_col]).to_csv(R / "e130_scores.csv", index=False)
    (R / "e130_result.json").write_text(json.dumps(dict(reading=reading, **out)))


if __name__ == "__main__":
    main()
