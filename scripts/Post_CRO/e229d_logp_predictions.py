#!/usr/bin/env python
"""
E229d (declared in docs/experiment_log.md BEFORE it is run): FROZEN logP PREDICTIONS for the E229 compounds (or any SMILES list), written before the lab. Uses only Crippen logP; no model, no table. Production untouched; no gate moves; output is PRIVATE and never sent to the CRO.

USAGE
  python scripts\\e229d_logp_predictions.py predict [--package e229|e229e]   (default package e229: reports\\e229_master.csv, status ACTIVE rows; e229e: reports\\e229e_master.csv, writes reports\\e229e_logp_predictions_PRIVATE.csv, no pairs)
  python scripts\\e229d_logp_predictions.py predict --package e229e --zones reports\\e231_logp_zones.json   (E231 candidate zones: LOW / MID (logP-UNCERTAIN) / WINDOW; the readout R1 still compares WINDOW with LOW; MID is listed and not counted)
  python scripts\\e229d_logp_predictions.py predict --input FILE.csv --smiles-col smiles --out reports\\e229d_logp_predictions_PRIVATE.csv
  (predict then ends with a LIST of every logP-ACTIVE-LEANING compound: all master columns, logP band/border, and every flag of reports\\phase3_table_newC2.csv when it exists; also written to reports\\<package>_predicted_actives_PRIVATE.txt; --no-list switches it off; display only, nothing in the calls changes)
  python scripts\\e229d_logp_predictions.py readout --results LAB.csv --tag TAG       (after the lab; needs the predictions file; same LAB.csv as E229)

DECLARED PREDICTIONS (from E216-E218, E220; fixed here)
 P1 BAND: logP < 4.0 -> LOW (labelled actives are the minority; lift -0.11 at 3-4, -0.44 at 2-3); 4.0 <= logP <= 5.45 -> WINDOW (lift +0.09 at 4-5, +0.17 at >= 5, no ranking inside it); logP > 5.45 -> ABOVE-CAP (outside the labelled range and the safety cap; not predicted).
 P2 CALL: WINDOW = logP-ACTIVE-LEANING; LOW = logP-INACTIVE-LEANING; ABOVE-CAP = NOT PREDICTED. A lean, not a verdict.
 P3 PAIRS (E229 design): inside each pair P01-P20 the member with the higher logP is predicted the more active one (within-cluster concordance 0.718, lower bound 0.633, E217 Part D); the predicted-more-active member and the logP difference are written for each pair.
READINGS (after the lab; HIT = EC50 <= 10 uM in both runs and parental_active == 0; evaluable as in E229)
 R1 BAND: hit rate in WINDOW vs LOW (one-sided Fisher alpha 0.10): SUPPORTED if WINDOW higher and p <= 0.10; REVERSED if LOW higher and reversed p <= 0.10; else INCONCLUSIVE.
 R2 PAIRS: among pairs with exactly one hit (discordant), the share in which the higher-logP member is the hit; exact two-sided-reported, one-sided binomial test against 0.5 at alpha 0.10 (the E229 sign test); pairs with 0 or 2 hits are listed, not counted.
 R3 AUC of logP vs HIT over all evaluable compounds (bootstrap 5,000).
 R4 BORDERLINE (descriptive; added 2026-11-25 before any lab number): hit counts by flag class. FLAG (written in the predictions file, never changes the call): within --border-delta (default 0.5, about the error of Crippen logP) of the 4.0 cut-off or the 5.45 cap: BORDERLINE-FAIL-DOWN (3.5 <= logP < 4.0, called LOW), BORDERLINE-PASS-LOW (4.0-4.5, called WINDOW), BORDERLINE-PASS-CAP (4.95-5.45, called WINDOW), BORDERLINE-FAIL-UP (5.45-5.95, called ABOVE-CAP).
Predictions (mine, blind): (1) >= 12 of the 20 pairs have |dlogP| >= 0.5 (80 %); (2) R1 INCONCLUSIVE 70 % / SUPPORTED 25 % / REVERSED 5 %; (3) fewer than 6 discordant pairs (65 %), so R2 cannot reach p <= 0.10 (70 %); (4) AUC of logP vs HIT between 0.45 and 0.70 (70 %).
Caveats: the E229 strata are built on logP, so R1 largely repeats the E219 trend test; n is small; logP is a calculated value (Crippen), not measured.
"""
import argparse, json
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import fisher_exact, binomtest, mannwhitneyu
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen
RDLogger.DisableLog("rdApp.*")
GATE, UB = 4.0, 5.45
R = Path("reports")
PKGS = {"e229": "e229_master.csv", "e229e": "e229e_master.csv"}

def paths(a):
    """package -> (default input master, predictions file, readout prefix)."""
    pkg = a.package
    pred = R / ("e229d_logp_predictions_PRIVATE.csv" if pkg == "e229" else f"{pkg}_logp_predictions_PRIVATE.csv")
    pre = "e229d_readout_" if pkg == "e229" else f"{pkg}_logp_readout_"
    return R / PKGS[pkg], pred, pre

ZONES = None   # set from --zones (E231 candidate zones file); None = the fixed declared bands

def band(x):
    if ZONES:
        if x > UB: return "ABOVE-CAP"
        for z in ZONES:
            if z["lo"] <= x < z["hi"] or (x == z["hi"] == UB): return z["band"]
        return "ABOVE-CAP"
    return "LOW" if x < GATE else ("WINDOW" if x <= UB else "ABOVE-CAP")

def border(x, d):
    """BORDERLINE flag (descriptive, does not change the call): within d (default 0.5, about the error of Crippen logP) of the 4.0 cut-off or of the 5.45 cap."""
    if x != x: return ""
    if GATE - d <= x < GATE: return "BORDERLINE-FAIL-DOWN"      # called LOW, just under the cut-off
    if GATE <= x < GATE + d: return "BORDERLINE-PASS-LOW"       # called WINDOW, just over the cut-off
    if UB - d < x <= UB: return "BORDERLINE-PASS-CAP"           # called WINDOW, just under the cap
    if UB < x <= UB + d: return "BORDERLINE-FAIL-UP"            # called ABOVE-CAP, just over the cap
    return ""

LEAN = {"LOW": "logP-INACTIVE-LEANING", "MID": "logP-UNCERTAIN", "WINDOW": "logP-ACTIVE-LEANING", "ABOVE-CAP": "NOT PREDICTED"}

FLAGCOLS = ["n_flags", "tier", "herg_flag", "herg_p", "pgp_both", "pgp_flag", "abcb1_flag", "pgp_p", "abcg2_flag", "sa_class", "pains", "cross_active_1511", "cross_active_2648",
            "bbb_caution", "bbb_votes", "bbb_own_p", "dili_flag", "efflux_votes", "cyp_n_inhib", "flux_artefact_risk", "avail_status"]
COUNTED = {"n_flags", "tier", "herg_flag", "pgp_both", "sa_class", "pains", "cross_active_1511"}

def _can(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m else None

def print_active_list(d, a, out_txt):
    """Display only: list every logP-ACTIVE-LEANING compound with all its information and flags (joined from the vendor table by canonical SMILES)."""
    act = d[d["logP_call"] == LEAN["WINDOW"]].copy()
    tf = R / "phase3_table_newC2.csv"
    flagcols = []
    if tf.exists() and a.smiles_col in act.columns:
        t = pd.read_csv(tf, dtype=str, keep_default_na=False)
        flagcols = [c for c in FLAGCOLS if c in t.columns and c not in act.columns]
        t["_can"] = t["smiles"].map(_can) if "smiles" in t.columns else None
        act["_can"] = act[a.smiles_col].map(_can)
        act = act.merge(t[["_can"] + flagcols].drop_duplicates("_can"), on="_can", how="left").drop(columns="_can")
        note = f"flags joined from {tf} (counted in n_flags: tier, herg, pgp_both, sa CAUTION/FAIL, pains, cross_active_1511; the others are shown, not counted)"
    else:
        note = f"{tf} not found or no smiles column: only the columns of the input file are shown (run e229f_flag_report.py for the flags)"
    sortc = "rank_best" if "rank_best" in act.columns else None
    if sortc: act = act.assign(_k=pd.to_numeric(act[sortc], errors="coerce")).sort_values("_k").drop(columns="_k")
    lines = [f"PREDICTED ACTIVES (logP-ACTIVE-LEANING): {len(act)} of {len(d)} compounds  [package {a.package}]", note, "A lean from calculated logP only, not a verdict; KEEP PRIVATE.", ""]
    skip = {"logP_call"}
    for k, (_, r) in enumerate(act.iterrows(), 1):
        head = f"{k:>3}. {r.get('blind_id', r.get('item', '?'))}   logP {float(r['logP_calc']):.2f}  band {r['logP_band']}  border {r['logP_border'] or 'none'}"
        lines.append(head)
        for c in act.columns:
            if c in skip or c in ("blind_id", "logP_calc", "logP_band", "logP_border") or c in flagcols: continue
            v = r[c]
            if v == "" or (isinstance(v, float) and v != v): continue
            lines.append(f"       {c}: {v}")
        fl = [f"{c}={r[c]}{'*' if c in COUNTED else ''}" for c in flagcols if str(r[c]) not in ("", "nan")]
        if fl: lines.append("       FLAGS (* = counted): " + ", ".join(fl))
        lines.append("")
    txt = "\n".join(lines)
    print("\n" + txt)
    Path(out_txt).write_text(txt, encoding="utf-8")
    print(f"written {out_txt} (KEEP PRIVATE)")

def cmd_predict(a):
    global ZONES
    if a.zones:
        ZONES = json.loads(Path(a.zones).read_text())["zones"]
        print(f"USING CANDIDATE ZONES from {a.zones}: " + ", ".join(f"{z['lo']:.2f}-{z['hi']:.2f} {z['band']}" for z in ZONES) + "  (declare this in the log before the order is sent)")
    dmaster, dpred, _ = paths(a)
    f = Path(a.input) if a.input else dmaster
    if not f.exists():
        raise SystemExit(f"{f} not found: run the package build first (or pass --input FILE)")
    d = pd.read_csv(f, dtype=str, keep_default_na=False)
    print(f"package {a.package}: {len(d)} rows from {f}")
    if "status" in d.columns:
        d = d[d["status"] == "ACTIVE"].copy()
    if a.smiles_col not in d.columns:
        raise SystemExit(f"column {a.smiles_col} not in {f}; columns: {list(d.columns)}")
    lp = []
    for s in d[a.smiles_col]:
        m = Chem.MolFromSmiles(s)
        lp.append(Crippen.MolLogP(m) if m else np.nan)
    d["logP_calc"] = lp
    d["logP_band"] = [band(x) if x == x else "UNPARSED" for x in lp]
    d["logP_call"] = d["logP_band"].map(LEAN).fillna("NOT PREDICTED")
    d["logP_border"] = [border(x, a.border_delta) for x in lp]
    print("borderline flags (delta %.2f): " % a.border_delta + str(d["logP_border"].replace("", "none").value_counts().to_dict()))
    def _cls(r):
        if r["logP_border"]: return r["logP_border"]
        return {"WINDOW": "PASS (clear)", "LOW": "FAIL-LOW (clear)", "ABOVE-CAP": "FAIL-ABOVE-CAP (clear)", "MID": "UNCERTAIN-ZONE (clear)"}.get(r["logP_band"], r["logP_band"])
    ms = R / f"{a.package}_model_scores_PRIVATE.csv"
    if ms.exists() and "blind_id" in d.columns:
        sc = pd.read_csv(ms, dtype={"blind_id": str}); add = [c for c in ("rank_W", "rank_C", "pctW", "pctC", "source") if c in sc.columns and c not in d.columns]
        d = d.merge(sc[["blind_id"] + add], on="blind_id", how="left"); print(f"rank_W / rank_C / source merged from {ms}")
    else:
        print(f"NOTE: {ms} not found: run e229g_per_model_scores.py scores to see the W and C ranks and the per-ranking split")
    d["_cls"] = d.apply(_cls, axis=1)
    order = ["PASS (clear)", "BORDERLINE-PASS-LOW", "BORDERLINE-PASS-CAP", "UNCERTAIN-ZONE (clear)", "BORDERLINE-FAIL-DOWN", "FAIL-LOW (clear)", "BORDERLINE-FAIL-UP", "FAIL-ABOVE-CAP (clear)"]
    sets = [("all", pd.Series(True, index=d.index))] + [(f"{c}<=500", pd.to_numeric(d[c], errors="coerce") <= 500) for c in ("rank_best", "rank_W", "rank_C") if c in d.columns]
    print(f"\nlogP FLAG SUMMARY ({len(d)} compounds; PASS = called WINDOW, i.e. {GATE} <= logP <= {UB}); columns = all compounds, then those inside the top 500 of each ranking:")
    print(f"  {'':<34}" + "".join(f"{n:>16}" for n, _ in sets))
    present = list(d["_cls"].unique())
    for k in order + [k for k in present if k not in order]:
        if k in present or k in order[:4]: print(f"  {k:<34}" + "".join(f"{int((d['_cls'] == k)[m_].sum()):>16}" for _, m_ in sets))
    print(f"  {'TOTAL PASS (clear + borderline)':<34}" + "".join(f"{int(((d['logP_band'] == 'WINDOW') & m_).sum()):>16}" for _, m_ in sets))
    print(f"  {'  of which borderline':<34}" + "".join(f"{int((d['logP_border'].str.startswith('BORDERLINE-PASS') & m_).sum()):>16}" for _, m_ in sets))
    d = d.drop(columns="_cls")
    if "pair" in d.columns and "stratum" in d.columns:
        d["pair_pred_more_active"] = ""
        d["pair_dlogP"] = np.nan
        for p, g in d[d["stratum"].isin(["HIGH", "LOW"])].groupby("pair"):
            if len(g) == 2 and g["logP_calc"].notna().all():
                i = g["logP_calc"].idxmax()
                d.loc[i, "pair_pred_more_active"] = "YES"
                d.loc[g.index, "pair_dlogP"] = float(g["logP_calc"].max() - g["logP_calc"].min())
    keep = [c for c in ("blind_id", "item", "arm", "stratum", "pair", a.smiles_col, "logP_calc", "logP_band", "logP_call", "logP_border", "rank_best", "rank_W", "rank_C", "source", "pair_pred_more_active", "pair_dlogP") if c in d.columns]
    out = Path(a.out) if a.out else dpred; d[keep].to_csv(out, index=False)
    print(d["logP_band"].value_counts().to_dict())
    if "pair_dlogP" in d.columns:
        pd_ = d.dropna(subset=["pair_dlogP"]).drop_duplicates("pair")
        print(f"pairs {len(pd_)}; |dlogP| >= 0.5 in {int((pd_['pair_dlogP'] >= 0.5).sum())}; median dlogP {pd_['pair_dlogP'].median():.2f}")
    print(f"written {out} (KEEP PRIVATE, never send to the CRO)")
    if not a.no_list:
        print_active_list(d, a, a.list_file or (R / f"{a.package}_predicted_actives_PRIVATE.txt"))

def num(x):
    x = str(x).strip()
    if x.startswith(">"): return 999.0
    try: return float(x)
    except ValueError: return np.nan

def cmd_readout(a):
    _, dpred, pre = paths(a)
    out = R / f"{pre}{a.tag}.json"
    if out.exists(): raise SystemExit(f"{out} exists; use another --tag")
    c = pd.read_csv(Path(a.predictions) if getattr(a, "predictions", None) else dpred, dtype={"blind_id": str})
    if "pair_pred_more_active" in c.columns:
        c["pair_pred_more_active"] = c["pair_pred_more_active"].fillna("")
    lab = pd.read_csv(a.results, dtype={"blind_id": str}, keep_default_na=False)
    lab["blind_id"] = lab["blind_id"].str.strip()
    d = c.merge(lab, on="blind_id", how="left")
    d["r1"] = d["ec50_uM_run1"].map(num); d["r2"] = d["ec50_uM_run2"].map(num)
    d["par"] = pd.to_numeric(d["parental_active"], errors="coerce")
    ok = d["r1"].notna() & d["par"].notna()
    if "purity_pct" in d.columns:
        ok &= ~(pd.to_numeric(d["purity_pct"], errors="coerce") < 85)
    ev = d[ok].copy(); ev["HIT"] = (ev["r1"] <= 10) & (ev["r2"] <= 10) & (ev["par"] == 0)
    res = dict(tag=a.tag, n_evaluable=int(len(ev)), n_hits=int(ev["HIT"].sum()))
    w, l = ev[ev["logP_band"] == "WINDOW"], ev[ev["logP_band"] == "LOW"]
    if len(w) and len(l):
        t = [[int(w["HIT"].sum()), len(w) - int(w["HIT"].sum())], [int(l["HIT"].sum()), len(l) - int(l["HIT"].sum())]]
        _, p = fisher_exact(t, alternative="greater"); _, pr = fisher_exact(t, alternative="less")
        hw, hl = t[0][0] / len(w), t[1][0] / len(l)
        res["R1"] = dict(window=f"{t[0][0]}/{len(w)}", low=f"{t[1][0]}/{len(l)}", p_greater=p, p_less=pr,
                         verdict="SUPPORTED" if hw > hl and p <= 0.10 else ("REVERSED" if hw < hl and pr <= 0.10 else "INCONCLUSIVE"))
    else:
        res["R1"] = dict(verdict="NOT EVALUABLE (an empty band)")
    disc = both = none = 0; won = 0
    if "pair_pred_more_active" in ev.columns and "pair" in ev.columns:
        for p, g in ev[ev["pair_pred_more_active"].isin(["YES", ""]) & ev["pair"].notna()].groupby("pair"):
            if len(g) != 2: continue
            h = g["HIT"].sum()
            if h == 1:
                disc += 1; won += int(g[g["pair_pred_more_active"] == "YES"]["HIT"].iloc[0])
            elif h == 2: both += 1
            else: none += 1
    res["R2"] = dict(discordant=disc, higher_logP_is_hit=won, both_hit=both, none_hit=none)
    if disc:
        res["R2"]["p_one_sided"] = binomtest(won, disc, 0.5, alternative="greater").pvalue
        res["R2"]["verdict"] = "SUPPORTED" if res["R2"]["p_one_sided"] <= 0.10 else "INCONCLUSIVE"
    else:
        res["R2"]["verdict"] = "NOT EVALUABLE (no discordant pair)"
    if "logP_border" in ev.columns:
        ev["logP_border"] = ev["logP_border"].fillna("")
        res["R4"] = {(k or "not borderline"): f"{int(g['HIT'].sum())}/{len(g)}" for k, g in ev.groupby("logP_border")}
    y = ev["HIT"].astype(int).values; s = ev["logP_calc"].astype(float).values
    def auc(yy, ss):
        if yy.sum() in (0, len(yy)): return np.nan
        return mannwhitneyu(ss[yy == 1], ss[yy == 0]).statistic / (yy.sum() * (len(yy) - yy.sum()))
    rng = np.random.default_rng(229); b = []
    for _ in range(5000):
        i = rng.integers(0, len(y), len(y)); v = auc(y[i], s[i])
        if v == v: b.append(v)
    res["R3"] = dict(auc=auc(y, s), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])] if b else None)
    print(json.dumps(res, indent=1, default=str)); out.write_text(json.dumps(res, indent=1, default=str))
    print(f"written {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("predict"); p.add_argument("--input", default=None); p.add_argument("--smiles-col", default="smiles"); p.add_argument("--out", default=None); p.add_argument("--no-list", action="store_true", help="do not print the list of predicted actives"); p.add_argument("--list-file", default=None, help="text file for the list (default reports\\<package>_predicted_actives_PRIVATE.txt)"); p.add_argument("--border-delta", type=float, default=0.5, help="width of the BORDERLINE flag around the 4.0 cut-off and the 5.45 cap (default 0.5)"); p.add_argument("--zones", default=None, help="optional E231 zones file (reports\\e231_logp_zones.json): 3-zone bands LOW / MID / WINDOW instead of the fixed 4.0 cut-off")
    r = sp.add_parser("readout"); r.add_argument("--results", required=True); r.add_argument("--tag", required=True); r.add_argument("--predictions", default=None)
    for p_ in (p, r):
        p_.add_argument("--package", choices=sorted(PKGS), default="e229", help="e229 = stratified 60-compound package (default); e229e = top-100 + controls package (no pairs: only the band reading and the AUC apply)")
    a = ap.parse_args()
    cmd_predict(a) if a.cmd == "predict" else cmd_readout(a)
