#!/usr/bin/env python
"""
E229c (declared in docs/experiment_log.md BEFORE it is run): PRE-CRO ACTIVE / UNCERTAIN / INACTIVE CALLS for the E229 compounds, and the post-lab check of those calls.
Production models, e229_order_sheet.csv and e229_master.csv are NOT modified; nothing is adopted as a model; no gate moves. Calls are written to a separate PRIVATE file and are never sent to the CRO.

COMMANDS
  RANK COLUMN (added 2026-11-25, declared before any real run): --rank-col rank_best (default, unchanged) | rank_W | rank_C | all  (call only). Point 1 then uses that column (<= 500). rank_W / rank_C are read from reports\\<package>_model_scores_PRIVATE.csv (run e229g_per_model_scores.py scores first). Calls go to reports\\<package>_calls_PRIVATE.csv for rank_best and reports\\<package>_calls_<rank_col>_PRIVATE.csv for the others; readout --rank-col reads the matching file and writes <package>_calls_<rank_col>_readout_<tag>.json (prefix e229c_readout_ for package e229). Only point 1's column changes; points 2-4, labels and readings are as declared.
  call      python scripts\\e229c_precro_calls.py call [--package e229|e229e] [--master FILE]   (default package e229; e229e reads reports\\e229e_master.csv and writes reports\\e229e_calls_PRIVATE.csv; the arm column is used as the stratum)
            Reads reports\\e229_master.csv (status ACTIVE rows) and, if present, reports\\phase3_table_newC2.csv (n_flags) and reports\\phase3_table_newW_ad.csv (ad_band), joined on canonical SMILES. Writes reports\\e229c_calls_PRIVATE.csv. A missing table or column is reported and that point is scored 0 (never guessed).
  readout   python scripts\\e229c_precro_calls.py readout --results LAB.csv --tag TAG [--package e229|e229e]
            Same LAB.csv as E229 (blind_id, ec50_uM_run1, ec50_uM_run2, parental_active, optional purity_pct). Run AFTER e229_round1_package.py readout. Writes reports\\e229c_readout_<tag>.json. Refuses to overwrite the same tag.

DECLARED CALL RULE (fixed here; no tuning after any lab number)
 Points (0-4), one each: (1) rank_best <= 500 (inside the E219/E220 design universe); (2) 4.0 <= logP <= 5.45 (E217: below about 4 labelled actives are the minority; above 5.45 outside the labelled range and the safety cap); (3) AD band IN or BORDER (E178; OUT = exploratory); (4) n_flags == 0 (assay-interference, reactivity, hERG, P-gp and DILI-type flags of the vendor table, E217 eligibility).
 PREDICTED-ACTIVE = 4 points; PREDICTED-INACTIVE = 0-1 points; UNCERTAIN = 2-3 points. The call is a graded evidence label, never a verdict; logP carries one of four points because within-series it is the strongest known single separator (E216: 0.721 [0.636, 0.795]; E217: threshold at about 4, chance above 4) but it also correlates with the safety flags (E217 Part B).
DECLARED READINGS (after the lab file exists; HIT = EC50 <= 10 uM in both runs and parental_active == 0; evaluable as in E229)
 R1 PRECISION of PREDICTED-ACTIVE (hits / evaluable, Wilson 95 %) and RECALL (share of all hits that were called PREDICTED-ACTIVE).
 R2 SEPARATION: one-sided Fisher exact, hit rate of PREDICTED-ACTIVE vs all other evaluable calls, alpha 0.10: SEPARATES if hit rate higher and p <= 0.10; REVERSED if lower and reversed p <= 0.10; else INCONCLUSIVE (power reported: with <= 10 PREDICTED-ACTIVE it is low and INCONCLUSIVE is never read as 'no effect').
 R3 POINTS as a score: AUC of points vs HIT (Mann-Whitney, bootstrap 5,000); LOGP-ONLY comparison: AUC of logP vs HIT on the same compounds, and the difference with its bootstrap interval. The calls ADD VALUE over logP only if the lower bound of (AUC points - AUC logP) > 0.
 R4 PREDICTED-INACTIVE check: number of hits among PREDICTED-INACTIVE (a hit there is a false negative of the rule; reported by blind id).
Predictions (mine, blind, before any lab number): (1) call gives <= 12 PREDICTED-ACTIVE of the 60 (65 %); (2) PREDICTED-ACTIVE hit rate <= 20 % (75 %); (3) R2 INCONCLUSIVE (75 %), SEPARATES (20 %), REVERSED (5 %); (4) R3 does NOT add over logP (80 %); (5) at least one hit among PREDICTED-INACTIVE or UNCERTAIN (80 %).
Caveats: n is about 40-60; the points were chosen from earlier retrospective results (E216-E218), not from the lab; hit definitions of the lab and of E229 coincide; calls and E229 strata are correlated (the HIGH stratum is built from the same variables).
"""
import argparse, json
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import fisher_exact, mannwhitneyu
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
GATE, UB = 4.0, 5.45
R = Path("reports")

PKGS = {"e229": "e229_master.csv", "e229e": "e229e_master.csv"}

def paths(a):
    """package -> (master file, calls file, readout prefix). --master overrides the master path."""
    pkg = a.package
    master = Path(a.master) if getattr(a, "master", None) else R / PKGS[pkg]
    rc = getattr(a, "rank_col", "rank_best"); rc = "rank_best" if rc == "all" else rc; sfx = "" if rc == "rank_best" else f"_{rc}"
    calls = R / (f"e229c_calls{sfx}_PRIVATE.csv" if pkg == "e229" else f"{pkg}_calls{sfx}_PRIVATE.csv")
    pre = (f"e229c{sfx}_readout_" if pkg == "e229" else f"{pkg}_calls{sfx}_readout_")
    return master, calls, pre

def can(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m else None

def label(p):
    return "PREDICTED-ACTIVE" if p >= 4 else ("PREDICTED-INACTIVE" if p <= 1 else "UNCERTAIN")

def cmd_call(a):
    if a.rank_col == "all":
        import copy
        for rc in ("rank_best", "rank_W", "rank_C"):
            b = copy.copy(a); b.rank_col = rc; print(f"\n===== rank column {rc} ====="); cmd_call(b)
        return
    master, calls, _ = paths(a)
    if not master.exists():
        raise SystemExit(f"{master} not found: run the package build first (or pass --master FILE)")
    m = pd.read_csv(master, dtype={"blind_id": str}, keep_default_na=False)
    if "status" in m.columns:
        m = m[m["status"] == "ACTIVE"].copy()
    if "stratum" not in m.columns:
        m["stratum"] = m["arm"] if "arm" in m.columns else "ALL"
    for c_ in ("item", "pair"):
        if c_ not in m.columns:
            m[c_] = ""
    print(f"package {a.package}: {len(m)} compounds from {master}")
    m["can"] = m["smiles"].map(can)
    if a.rank_col != "rank_best":
        ms = R / f"{a.package}_model_scores_PRIVATE.csv"
        if not ms.exists(): raise SystemExit(f"{ms} not found: run  python scripts\\e229g_per_model_scores.py scores --package {a.package}  first")
        sc = pd.read_csv(ms, dtype={"blind_id": str})
        if a.rank_col not in sc.columns: raise SystemExit(f"{a.rank_col} not in {ms}")
        m = m.drop(columns=[c for c in ("rank_W", "rank_C") if c in m.columns]).merge(sc[["blind_id", a.rank_col]], on="blind_id", how="left")
        print(f"rank column {a.rank_col}: {int(m[a.rank_col].isna().sum())} compounds without a score (point 1 = 0)")
    for c in ("rank_best", "logP") + (() if a.rank_col == "rank_best" else (a.rank_col,)):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    nf, ad = {}, {}
    f = R / "phase3_table_newC2.csv"
    if f.exists():
        t = pd.read_csv(f)
        if "n_flags" in t.columns and "smiles" in t.columns:
            nf = dict(zip(t["smiles"].map(can), pd.to_numeric(t["n_flags"], errors="coerce")))
        else:
            print("NOTE: phase3_table_newC2.csv has no smiles/n_flags column: point 4 scored 0")
    else:
        print("NOTE: phase3_table_newC2.csv missing: point 4 scored 0")
    f = R / "phase3_table_newW_ad.csv"
    if f.exists():
        t = pd.read_csv(f)
        if "ad_band" in t.columns and "smiles" in t.columns:
            ad = dict(zip(t["smiles"].map(can), t["ad_band"]))
        else:
            print("NOTE: phase3_table_newW_ad.csv has no smiles/ad_band column: point 3 scored 0")
    else:
        print("NOTE: phase3_table_newW_ad.csv missing: point 3 scored 0")
    m["n_flags"] = m["can"].map(nf)
    m["ad_band"] = m["can"].map(ad)
    m["p1_rank"] = (m[a.rank_col] <= 500).astype(int)
    m["p2_logp"] = ((m["logP"] >= GATE) & (m["logP"] <= UB)).astype(int)
    m["p3_ad"] = m["ad_band"].isin(["IN", "BORDER"]).astype(int)
    m["p4_flags"] = (m["n_flags"] == 0).astype(int)
    m["points"] = m[["p1_rank", "p2_logp", "p3_ad", "p4_flags"]].sum(axis=1)
    m["call"] = m["points"].map(label)
    cols = ["blind_id", "item", "stratum", "pair", "rank_best"] + ([] if a.rank_col == "rank_best" else [a.rank_col]) + ["logP", "ad_band", "n_flags", "p1_rank", "p2_logp", "p3_ad", "p4_flags", "points", "call"]
    m[cols].to_csv(calls, index=False)
    print(m.groupby(["stratum", "call"]).size().unstack(fill_value=0))
    print("points distribution:", m["points"].value_counts().sort_index().to_dict())
    print(f"written {calls} (KEEP PRIVATE, never send to the CRO)")

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    if y.sum() == 0 or y.sum() == len(y): return np.nan
    return mannwhitneyu(s[y == 1], s[y == 0]).statistic / (y.sum() * (len(y) - y.sum()))

def num(x):
    x = str(x).strip()
    if x.startswith(">"): return 999.0
    try: return float(x)
    except ValueError: return np.nan

def cmd_readout(a):
    _, calls, pre = paths(a)
    out = R / f"{pre}{a.tag}.json"
    if out.exists(): raise SystemExit(f"{out} exists; use another --tag")
    c = pd.read_csv(calls, dtype={"blind_id": str})
    lab = pd.read_csv(a.results, dtype={"blind_id": str}, keep_default_na=False)
    lab["blind_id"] = lab["blind_id"].str.strip()
    d = c.merge(lab, on="blind_id", how="left")
    d["r1"] = d["ec50_uM_run1"].map(num); d["r2"] = d["ec50_uM_run2"].map(num)
    d["par"] = pd.to_numeric(d["parental_active"], errors="coerce")
    ok = d["r1"].notna() & d["par"].notna()
    if "purity_pct" in d.columns:
        pu = pd.to_numeric(d["purity_pct"], errors="coerce")
        ok &= ~(pu < 85)
    ev = d[ok].copy()
    ev["HIT"] = (ev["r1"] <= 10) & (ev["r2"] <= 10) & (ev["par"] == 0)
    y = ev["HIT"].astype(int).values
    isA = (ev["call"] == "PREDICTED-ACTIVE").values
    kA, nA = int(y[isA].sum()), int(isA.sum()); kO, nO = int(y[~isA].sum()), int((~isA).sum())
    res = dict(tag=a.tag, n_evaluable=int(len(ev)), n_hits=int(y.sum()), calls=ev["call"].value_counts().to_dict())
    res["R1"] = dict(precision=f"{kA}/{nA}", wilson=wilson(kA, nA), recall=f"{kA}/{int(y.sum())}")
    if nA and nO:
        _, p = fisher_exact([[kA, nA - kA], [kO, nO - kO]], alternative="greater")
        _, pr = fisher_exact([[kA, nA - kA], [kO, nO - kO]], alternative="less")
        hA, hO = kA / nA, kO / nO
        v = "SEPARATES" if (hA > hO and p <= 0.10) else ("REVERSED" if (hA < hO and pr <= 0.10) else "INCONCLUSIVE")
        res["R2"] = dict(hit_rate_active=hA, hit_rate_other=hO, p_greater=p, p_less=pr, verdict=v)
    else:
        res["R2"] = dict(verdict="NOT EVALUABLE (an empty group)")
    rng = np.random.default_rng(229)
    pts, lp = ev["points"].values.astype(float), pd.to_numeric(ev["logP"], errors="coerce").values
    a_p, a_l = auc(y, pts), auc(y, lp); dl = []
    for _ in range(5000):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() in (0, len(i)): continue
        dl.append(auc(y[i], pts[i]) - auc(y[i], lp[i]))
    lo, hi = (np.percentile(dl, [2.5, 97.5]) if dl else (np.nan, np.nan))
    res["R3"] = dict(auc_points=a_p, auc_logP=a_l, diff_ci=[float(lo), float(hi)], verdict="ADDS OVER logP" if lo > 0 else "DOES NOT ADD OVER logP")
    res["R4"] = dict(hits_in_inactive=ev[(ev["call"] == "PREDICTED-INACTIVE") & ev["HIT"]]["blind_id"].tolist(), hits_in_uncertain=ev[(ev["call"] == "UNCERTAIN") & ev["HIT"]]["blind_id"].tolist())
    print(json.dumps(res, indent=1, default=str))
    out.write_text(json.dumps(res, indent=1, default=str))
    print(f"written {out}. Prospective only if the order sheet was sent before any lab number; otherwise label RETROSPECTIVE.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    k = sp.add_parser("call"); k.add_argument("--rank-col", choices=["rank_best", "rank_W", "rank_C", "all"], default="rank_best", help="column used by point 1 (default rank_best; all = three runs)"); r = sp.add_parser("readout"); r.add_argument("--results", required=True); r.add_argument("--tag", required=True); r.add_argument("--rank-col", choices=["rank_best", "rank_W", "rank_C"], default="rank_best")
    for p_ in (k, r):
        p_.add_argument("--package", choices=sorted(PKGS), default="e229", help="e229 = stratified 60-compound package (default); e229e = top-100 + controls package")
        p_.add_argument("--master", default=None, help="explicit master csv (overrides --package's default file; needs blind_id, rank_best, logP, smiles)")
    a = ap.parse_args()
    cmd_call(a) if a.cmd == "call" else cmd_readout(a)
