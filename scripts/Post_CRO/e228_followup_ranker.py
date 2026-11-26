#!/usr/bin/env python
"""
E228 (declared in docs/experiment_log.md BEFORE it is run): ROUND-2 FOLLOW-UP RANKER = a separate, clearly labelled UNVALIDATED tool for ordering the ANALOGUES OF A CONFIRMED HIT. It is NOT part of the production W/C pipeline: it changes no production file, no gate, no ranking of the vendor table.
FUNCTION: given a hit (or a hit family) and a list of its analogues, rank the analogues so that likely actives come before likely inactives INSIDE that family (the within-series problem of E216-E227). It is not an activity classifier across families (that is W/C), not a potency predictor (Spearman with pEC50 was only about 0.4-0.55 in E222/E223b), and not a replacement for the assay. Retrospective evidence, 12 series: within-series AUC of logP 0.69, of the learned arm S_ORD 0.72, of the label-free routed arm 0.75 (nested, lower bound of the gain over S_ORD +0.003); i.e. a random active outranks a random inactive in about three of four pairs, and which of the two arms is better varies by series (logP 0.35-0.92).
RULE (frozen in E227): IND2 = Spearman(logP, heavy atoms) over all analogues of the set (no labels). IND2 > 0.649 -> ROUTE = S_ORD (learned arm, E222 recipe, trained on all 18 training series of the E216 extraction, descriptors centred within the set), otherwise ROUTE = LOGP (higher logP first). Every list is capped at logP <= 5.45 (E218 upper bound; above it a compound is listed but marked and moved below the cap). The ranking of the other arm and of MIX (mean percentile rank) is always printed next to it.
COMMANDS (from the project root):
  python scripts\\e228_followup_ranker.py train                         fit S_ORD once on the 18 training series, write models\\e228_followup_v1.joblib (no production model touched)
  python scripts\\e228_followup_ranker.py selftest                      retrospective check: ranks the Qian 2024 series (never in training) and must reproduce the E226 numbers (LOGP AUC 0.347, S_ORD about 0.69)
  python scripts\\e228_followup_ranker.py rank --analogues FILE.csv --name FAMILYNAME      FILE.csv needs a smiles column (optional id); writes reports\\e228_rank_<name>.csv and prints IND2, the route and warnings
  python scripts\\e228_followup_ranker.py evaluate --name FAMILYNAME --results RESULTS.csv  RESULTS.csv needs id (or smiles) and ec50_uM; A = EC50 <= 10 uM, I = EC50 > 10 uM; appends to reports\\e228_prospective_log.csv
DECLARED PASS RULES for the prospective use (fixed now, before any real family exists): per family with >= 5 A and >= 5 I, ROUTER CORRECT if the AUC of the routed arm >= the AUC of the other arm; families with fewer are logged as TOO FEW. MODULE SUPPORTED if >= 3 evaluable families, ROUTER CORRECT in at least 2 of every 3 (rounded up) AND the mean AUC of the routed arm >= 0.65; MODULE NOT SUPPORTED if >= 3 evaluable families and the mean AUC of the routed arm < 0.60 or ROUTER CORRECT in fewer than half; otherwise OPEN (and it stays labelled UNVALIDATED). A SUPPORTED reading does not adopt anything: it allows a declared proposal to use the tool for ordering decisions.
WARNINGS printed by rank: fewer than 8 analogues (IND2 unstable: route defaults to LOGP and is marked), median max similarity of the analogues to the training series (applicability, descriptive), analogues above the logP cap, duplicate structures. After round-1 results, retraining with the new family is a separate declared step (train a v2 with a new file name; never overwrite v1).
Caveats: 12 retrospective series carried the whole chain E216-E227; the router rests on one indicator and a gain interval whose lower bound is +0.003; S_ORD has never been validated on vendor-like or newly designed analogues; nothing here predicts potency or selectivity; the logP cap and the 4.0 gate (E216-E218) are descriptive properties of Crippen logP, not mechanisms.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # Post_CRO: make the scripts\ modules importable from Post_CRO\
for _d in (_pl.Path(__file__).resolve().parent, _pl.Path(__file__).resolve().parent.parent / "scripts"):
    if _d.is_dir() and str(_d) not in _sys.path: _sys.path.insert(0, str(_d))
import argparse
import datetime

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from e223b_qian2024_series import HGB, ORD, SERIES, centre, rd_desc
from e227_union_mix_router_design import THRESH, UB, clean_all

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
MIN_N = 8
MODEL = "e228_followup_v1.joblib"


def rank(x):
    return pd.Series(np.asarray(x, float)).rank(pct=True).to_numpy()


def mpath(R):
    return R.parent / "models" / MODEL


def train():
    import joblib
    R = DIRS["reports"]
    d = clean_all(R)
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    for c_ in "AGI":
        if c_ not in cnt.columns:
            cnt[c_] = 0
    trn = sorted(cnt.index[(cnt["A"] >= 1) & (cnt["I"] >= 1)])
    dt = d[d["series"].isin(trn)].reset_index(drop=True)
    RD = rd_desc([Chem.MolFromSmiles(s_) for s_ in dt["smiles"]])
    okc = [c_ for c_ in RD.columns if RD[c_].notna().mean() > 0.99 and RD[c_].std() > 1e-8]
    med = RD[okc].median()
    scl = StandardScaler().fit(RD[okc].fillna(med).to_numpy(float))
    Xtr = np.clip(scl.transform(RD[okc].fillna(med).to_numpy(float)), -6, 6)
    ser = dt["series"].to_numpy()
    ordy = np.array([ORD[x] for x in dt["label"]], float)
    w = 1.0 / np.sqrt(pd.Series(ser).map(pd.Series(ser).value_counts()).to_numpy())
    so = HistGradientBoostingRegressor(**HGB).fit(centre(Xtr, ser), centre(ordy[:, None], ser)[:, 0], sample_weight=w)
    fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in dt["smiles"]]
    out = dict(model=so, scaler=scl, okc=okc, med=med, thresh=THRESH, ub=UB, series=trn, n=len(dt), fps=fps, series_of=list(ser), created=datetime.datetime.now().isoformat(timespec="seconds"), version="v1")
    p = mpath(R)
    p.parent.mkdir(exist_ok=True)
    if p.exists():
        raise SystemExit(f"{p} exists: v1 is never overwritten (train a v2 under a new file name after a declared step)")
    joblib.dump(out, p)
    print(f"trained S_ORD on {len(dt)} compounds in {len(trn)} series; wrote {p}")


def load():
    import joblib
    p = mpath(DIRS["reports"])
    if not p.exists():
        raise SystemExit(f"{p} not found: run 'train' first")
    return joblib.load(p)


def rank_set(smiles, ids, M):
    mols, keep = [], []
    for i_, s_ in enumerate(smiles):
        m_ = standardize(s_) if isinstance(s_, str) else None
        if m_ is not None:
            mols.append(m_)
            keep.append(i_)
    if len(mols) < 3:
        raise SystemExit("fewer than 3 valid analogues")
    std = [Chem.MolToSmiles(m_) for m_ in mols]
    lp = np.array([Crippen.MolLogP(m_) for m_ in mols])
    ha = np.array([m_.GetNumHeavyAtoms() for m_ in mols], float)
    ind2 = float(spearmanr(lp, ha)[0]) if len(mols) >= 3 and np.ptp(lp) > 0 and np.ptp(ha) > 0 else float("nan")
    unstable = len(mols) < MIN_N or not np.isfinite(ind2)
    route = "LOGP" if (unstable or ind2 <= M["thresh"]) else "S_ORD"
    RD = rd_desc(mols)
    X = np.clip(M["scaler"].transform(RD[M["okc"]].fillna(M["med"]).to_numpy(float)), -6, 6)
    sc = M["model"].predict(X - X.mean(axis=0))
    mix = (rank(lp) + rank(sc)) / 2
    main = {"LOGP": lp, "S_ORD": sc}[route]
    capped = lp <= M["ub"]
    order = np.lexsort((-main, ~capped))          # capped compounds first, then by the routed score (descending)
    final = np.empty(len(mols), int)
    final[order] = np.arange(1, len(mols) + 1)
    fps = [GEN.GetFingerprint(m_) for m_ in mols]
    tr = M["fps"]
    maxsim = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, tr)) for f_ in fps])
    df = pd.DataFrame(dict(id=[ids[i_] for i_ in keep], smiles=std, logP=lp, HA=ha, S_ORD=sc, rank_LOGP=(-lp).argsort().argsort() + 1, rank_S_ORD=(-sc).argsort().argsort() + 1,
                           rank_MIX=(-mix).argsort().argsort() + 1, within_logP_cap=capped, route=route, final_rank=final, max_sim_training=maxsim)).sort_values("final_rank").reset_index(drop=True)
    return df, ind2, route, unstable


def cmd_rank(a):
    M = load()
    t = pd.read_csv(a.analogues)
    ids = list(t["id"]) if "id" in t.columns else [f"c{i_ + 1}" for i_ in range(len(t))]
    df, ind2, route, unstable = rank_set(list(t["smiles"]), ids, M)
    f = DIRS["reports"] / f"e228_rank_{a.name}.csv"
    df.to_csv(f, index=False)
    print(f"UNVALIDATED follow-up ranking for '{a.name}': {len(df)} analogues; IND2 (logP vs heavy atoms) {ind2:+.3f}; threshold {M['thresh']}; ROUTE = {route}")
    if unstable:
        print(f"  WARNING: fewer than {MIN_N} analogues or undefined IND2: the route defaults to LOGP and is not meaningful")
    print(f"  analogues above the logP cap {M['ub']}: {int((~df['within_logP_cap']).sum())}; median max Tanimoto to the training series {df['max_sim_training'].median():.2f}; duplicate structures {int(df['smiles'].duplicated().sum())}")
    print(df[["final_rank", "id", "logP", "HA", "S_ORD", "rank_LOGP", "rank_S_ORD", "rank_MIX"]].head(30).round(2).to_string(index=False))
    print(f"wrote {f}")


def auc(s, y):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else float("nan")


def cmd_selftest(a):
    M = load()
    sm = [s_[1] for s_ in SERIES]
    df, ind2, route, _ = rank_set(sm, [s_[0] for s_ in SERIES], M)
    ec = {s_[0]: s_[2] for s_ in SERIES}
    y = np.array([1 if ec[i_] <= 10 else 0 for i_ in df["id"]])
    print(f"SELFTEST on the Qian 2024 series (not in training): IND2 {ind2:+.3f} -> route {route} (E227: S_ORD)")
    for k, v in (("LOGP", df["logP"]), ("S_ORD", df["S_ORD"]), ("ROUTED final rank", -df["final_rank"])):
        print(f"  AUC {k:18s} {auc(v.to_numpy(float), y):.3f}")
    print("  expected from E226: LOGP 0.347, S_ORD about 0.695 (tiny differences possible: scaler fitted on the training set in this tool)")


def cmd_evaluate(a):
    R = DIRS["reports"]
    rk = pd.read_csv(R / f"e228_rank_{a.name}.csv")
    res = pd.read_csv(a.results)
    key = "id" if "id" in res.columns else "smiles"
    m = rk.merge(res[[key, "ec50_uM"]], on=key, how="inner")
    m = m[pd.to_numeric(m["ec50_uM"], errors="coerce").notna()].copy()
    y = (pd.to_numeric(m["ec50_uM"]) <= 10).astype(int).to_numpy()
    nA, nI = int(y.sum()), int((1 - y).sum())
    route = m["route"].iloc[0] if len(m) else "NA"
    arms = {"LOGP": m["logP"].to_numpy(float), "S_ORD": m["S_ORD"].to_numpy(float), "MIX": -m["rank_MIX"].to_numpy(float)}
    a_auc = {k: auc(v, y) for k, v in arms.items()}
    if nA < 5 or nI < 5:
        status = "TOO FEW (needs >= 5 A and >= 5 I)"
        correct = None
    else:
        other = "S_ORD" if route == "LOGP" else "LOGP"
        correct = bool(a_auc[route] >= a_auc[other])
        status = "ROUTER CORRECT" if correct else "ROUTER WRONG"
    print(f"family {a.name}: {len(m)} tested analogues, A {nA}, I {nI}; route {route}; AUC " + ", ".join(f"{k} {v:.3f}" for k, v in a_auc.items()) + f" -> {status}")
    f = R / "e228_prospective_log.csv"
    row = dict(family=a.name, date=datetime.date.today().isoformat(), n=len(m), A=nA, I=nI, route=route, auc_routed=a_auc.get(route), auc_LOGP=a_auc["LOGP"], auc_S_ORD=a_auc["S_ORD"], auc_MIX=a_auc["MIX"], status=status)
    L = pd.read_csv(f) if f.exists() else pd.DataFrame()
    L = pd.concat([L[L["family"] != a.name] if len(L) else L, pd.DataFrame([row])], ignore_index=True)
    L.to_csv(f, index=False)
    ev = L[L["status"].isin(["ROUTER CORRECT", "ROUTER WRONG"])]
    if len(ev) < 3:
        verdict = f"OPEN ({len(ev)} evaluable families, 3 needed); stays UNVALIDATED"
    else:
        n_ok = int((ev["status"] == "ROUTER CORRECT").sum())
        need = int(np.ceil(len(ev) * 2 / 3))
        mean_auc = float(ev["auc_routed"].mean())
        if n_ok >= need and mean_auc >= 0.65:
            verdict = f"MODULE SUPPORTED ({n_ok}/{len(ev)} correct, mean routed AUC {mean_auc:.3f}); allows a declared proposal, adopts nothing"
        elif mean_auc < 0.60 or n_ok < len(ev) / 2:
            verdict = f"MODULE NOT SUPPORTED ({n_ok}/{len(ev)} correct, mean routed AUC {mean_auc:.3f})"
        else:
            verdict = f"OPEN ({n_ok}/{len(ev)} correct, mean routed AUC {mean_auc:.3f}); stays UNVALIDATED"
    print("prospective record: " + verdict)
    print(f"appended to {f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    sub.add_parser("selftest")
    r = sub.add_parser("rank")
    r.add_argument("--analogues", required=True)
    r.add_argument("--name", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--name", required=True)
    e.add_argument("--results", required=True)
    a = ap.parse_args()
    ensure_directories()
    {"train": lambda: train(), "selftest": lambda: cmd_selftest(a), "rank": lambda: cmd_rank(a), "evaluate": lambda: cmd_evaluate(a)}[a.cmd]()


if __name__ == "__main__":
    main()
