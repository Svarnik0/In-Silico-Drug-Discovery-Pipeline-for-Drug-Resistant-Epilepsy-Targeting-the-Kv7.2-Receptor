#!/usr/bin/env python
"""
E229g (declared in docs/experiment_log.md BEFORE it is run): SEPARATE W AND C SCORES for a built package (descriptive; selection stays rank_best = min(rank_W, rank_C); production models, vendor table and master are NOT modified; no gate moves; nothing adopted).
USAGE (project root)
  python scripts\\e229g_per_model_scores.py scores [--package e229e|e229]          writes reports\\<package>_model_scores_PRIVATE.csv and prints the list
  python scripts\\e229g_per_model_scores.py readout --results LAB.csv --tag TAG [--package e229e|e229]   after the lab (same LAB.csv)
scores: joins rank_W, rank_C, pctW, pctC (and rank_best, top100_both when present) from reports\\phase3_table_newC2.csv onto reports\\<package>_master.csv by canonical SMILES. Adds: source = W (rank_W < rank_C) / C (rank_C < rank_W) / TIE; both_top = rank_W and rank_C both <= K, K = largest rank_best in the model arm. Prints, for the model arm, how many compounds each model brought in (source), how many are in both, and the Spearman correlation of rank_W and rank_C. Missing columns are reported, never invented.
READINGS (after the lab; HIT = EC50 <= 10 uM in both runs and parental_active == 0; purity < 85 % and compounds without two runs excluded, as in E229e)
 R1 AUC of -rank_W and of -rank_C against HIT inside the MODEL arm (bootstrap 5,000, 95 % interval). Caveat: the arm was chosen by min(rank_W, rank_C), so both ranks are range-restricted and correlated; AUCs are descriptive.
 R2 the same AUCs over model + CONTROL arms (wide rank range; controls sit at rank_best far below the model arm).
 R3 DIFFERENCE AUC(W) - AUC(C) in R2 (paired bootstrap 5,000): W BETTER if the interval is above 0, C BETTER if below 0, else INCONCLUSIVE. The same difference is reported for R1.
 R4 hit counts by source (W / C / TIE) in the model arm, and by both_top; descriptive only, no test.
Predictions (mine, blind): (1) R3 INCONCLUSIVE 75 %, W BETTER 15 %, C BETTER 10 %; (2) rank_W and rank_C Spearman < 0.6 in the model arm (60 %); (3) source W and source C each bring in >= 25 % of the model arm (65 %).
Caveats: few hits expected, so intervals will be wide; this does not confirm C (C stays NOT CONFIRMED unless the declared rule says otherwise); retrospective numbers are never logged as prospective hits.
"""
import argparse, json
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
R = Path("reports")
WC = ["rank_W", "rank_C", "pctW", "pctC", "rank_best", "top100_both"]

def can(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m else None

def load_master(pkg):
    f = R / f"{pkg}_master.csv"
    if not f.exists(): raise SystemExit(f"{f} not found: build the package first")
    m = pd.read_csv(f, dtype={"blind_id": str}, keep_default_na=False)
    return (m[m["status"] == "ACTIVE"].copy() if "status" in m.columns else m)

def cmd_scores(a):
    m = load_master(a.package); t = pd.read_csv(R / "phase3_table_newC2.csv")
    have = [c for c in WC if c in t.columns]; print("columns found:", have, "| not found:", [c for c in WC if c not in t.columns])
    if "rank_W" not in have or "rank_C" not in have: raise SystemExit("rank_W / rank_C not in the vendor table: cannot separate the models (tell me the real column names)")
    t["_can"] = t["smiles"].map(can); m["_can"] = m["smiles"].map(can)
    drop = [c for c in have if c in m.columns]
    j = m.drop(columns=drop).merge(t[["_can"] + have].drop_duplicates("_can"), on="_can", how="left").drop(columns="_can")
    j["source"] = np.where(j["rank_W"] < j["rank_C"], "W", np.where(j["rank_C"] < j["rank_W"], "C", "TIE"))
    mod = j[j["arm"] != "CONTROL"] if "arm" in j.columns else j
    K = float(pd.to_numeric(mod["rank_best"], errors="coerce").max()); j["both_top"] = (j["rank_W"] <= K) & (j["rank_C"] <= K); mod = j.loc[mod.index]
    j["source"] = j["source"].where(j["rank_W"].notna(), "NO-SCORE")
    print(f"package {a.package}: {len(j)} rows; model arm {len(mod)}; K = {K:.0f}")
    print("model arm, brought in by:", mod["source"].value_counts().to_dict(), "| in both top-K:", int(mod["both_top"].sum()))
    ok = mod.dropna(subset=["rank_W", "rank_C"])
    if len(ok) > 2: print(f"Spearman rank_W vs rank_C in the model arm: {spearmanr(ok['rank_W'], ok['rank_C'])[0]:.2f}")
    cols = [c for c in ("blind_id", "arm", "cluster", "rank_best", "rank_W", "rank_C", "pctW", "pctC", "source", "both_top", "smiles") if c in j.columns]
    out = R / f"{a.package}_model_scores_PRIVATE.csv"; j[cols].to_csv(out, index=False)
    print("\n  #  blind_id  arm      rank_best  rank_W  rank_C  pctW   pctC   source  both_top")
    for k, (_, r) in enumerate(j.sort_values("rank_best").iterrows(), 1):
        f = lambda c, w: f"{r[c]:>{w}.0f}" if c in r and r[c] == r[c] else " " * (w - 1) + "-"
        g = lambda c: f"{r[c]:.2f}" if c in r and r[c] == r[c] else "  - "
        print(f"{k:>3}  {r.get('blind_id', '?'):<8}  {r.get('arm', ''):<8} {f('rank_best', 9)} {f('rank_W', 7)} {f('rank_C', 7)}  {g('pctW')}  {g('pctC')}  {r['source']:<6}  {r['both_top']}")
    print(f"written {out} (KEEP PRIVATE, never send to the CRO)")

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float); p, n = s[y == 1], s[y == 0]
    if len(p) == 0 or len(n) == 0: return float("nan")
    return float(np.mean([(x > n).mean() + 0.5 * (x == n).mean() for x in p]))

def boot(y, s1, s2, nb=5000, seed=11):
    rng = np.random.default_rng(seed); y = np.asarray(y); a1, a2, d = [], [], []
    for _ in range(nb):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0 or y[i].sum() == len(i): continue
        x1, x2 = auc(y[i], s1[i]), auc(y[i], s2[i]); a1.append(x1); a2.append(x2); d.append(x1 - x2)
    q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])] if v else None
    return q(a1), q(a2), q(d), len(d)

def verdict(ci):
    if not ci: return "NOT EVALUABLE"
    return "W BETTER" if ci[0] > 0 else ("C BETTER" if ci[1] < 0 else "INCONCLUSIVE")

def cmd_readout(a):
    f = R / f"{a.package}_model_scores_PRIVATE.csv"
    if not f.exists(): raise SystemExit(f"{f} not found: run  scores --package {a.package}  first")
    s = pd.read_csv(f, dtype={"blind_id": str}); lab = pd.read_csv(a.results, dtype={"blind_id": str})
    d = s.merge(lab, on="blind_id", how="left", suffixes=("", "_lab"))
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    r1, r2, par = num("ec50_uM_run1"), num("ec50_uM_run2"), num("parental_active")
    pur = num("purity_pct") if "purity_pct" in d.columns else pd.Series(np.nan, index=d.index)
    ev = r1.notna() & r2.notna() & par.notna() & ~(pur < 85)
    d["HIT"] = ((r1 <= 10) & (r2 <= 10) & (par == 0)).astype(int); e = d[ev].dropna(subset=["rank_W", "rank_C"]).copy()
    res = dict(package=a.package, tag=a.tag, n_evaluable=int(len(e)), n_hits=int(e["HIT"].sum()))
    for name, g in (("R1_model_arm", e[e["arm"] != "CONTROL"]), ("R2_model_plus_control", e)):
        if g["HIT"].sum() == 0 or g["HIT"].sum() == len(g): res[name] = "NOT EVALUABLE (no hits or only hits)"; continue
        sw, sc = -g["rank_W"].values, -g["rank_C"].values
        cw, cc, cd, nb = boot(g["HIT"].values, sw, sc)
        res[name] = dict(n=int(len(g)), hits=int(g["HIT"].sum()), auc_W=auc(g["HIT"], sw), ci_W=cw, auc_C=auc(g["HIT"], sc), ci_C=cc, diff_W_minus_C=auc(g["HIT"], sw) - auc(g["HIT"], sc), ci_diff=cd, verdict=verdict(cd), boot_valid=nb)
    m = e[e["arm"] != "CONTROL"]
    res["R4_by_source"] = {k: f"{int(g['HIT'].sum())}/{len(g)}" for k, g in m.groupby("source")}
    res["R4_by_both_top"] = {str(k): f"{int(g['HIT'].sum())}/{len(g)}" for k, g in m.groupby("both_top")}
    out = R / f"{a.package}_model_readout_{a.tag}.json"
    if out.exists(): raise SystemExit(f"{out} exists: use a new tag (not overwritten)")
    print(json.dumps(res, indent=1, default=str))
    out.write_text(json.dumps(res, indent=1, default=str)); print(f"written {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("scores"); r = sp.add_parser("readout"); r.add_argument("--results", required=True); r.add_argument("--tag", required=True)
    for q in (p, r): q.add_argument("--package", choices=["e229", "e229e"], default="e229e")
    a = ap.parse_args(); cmd_scores(a) if a.cmd == "scores" else cmd_readout(a)
