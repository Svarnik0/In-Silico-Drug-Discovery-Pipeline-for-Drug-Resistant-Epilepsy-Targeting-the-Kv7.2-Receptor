#!/usr/bin/env python
"""
E231 (declared in docs/experiment_log.md BEFORE it is run): CALIBRATION OF THE logP BOUNDARIES of the pre-CRO calls (E229d) on the labelled literature, and the prospective re-fit after the lab. Production models untouched; no gate moves; nothing is adopted automatically: the script writes a zones file that E229d can be told to use (--zones), and the user decides.

COMMANDS
  retro   python scripts\\e231_logp_calibration.py retro            (no lab data; about 1-2 minutes; writes reports\\e231_logp_zones.json and reports\\e231_result.json; refuses to run twice without --force-rescore and a logged reason)
  fit     python scripts\\e231_logp_calibration.py fit --results LAB.csv --tag TAG [--package e229|e229e]     (after the lab; needs the master and the E229 LAB.csv; descriptive)

DATA (retro): identical to E216/E217: reports\\all_extractions_combined.csv, KNOPP_US9481653 excluded, merged series, flat-structure dedup, conflicting structures dropped, EVALUATION SERIES = >= 5 A and >= 5 I; Crippen logP; labels A vs I (G ignored).
PART 1, ZONES (the calibration of the calls). Bands <2, 2-3, 3-4, 4-5, >=5 (E217 edges). For each band the LIFT of the A share = mean over series with >= 4 A+I in the band of (A share in the band minus the series' own A share), series-bootstrap 95 % interval (5,000). Class of a band: ACTIVE-LEANING if the lower bound > 0; INACTIVE-LEANING if the upper bound < 0; otherwise UNCERTAIN; a band with fewer than 3 contributing series is UNCERTAIN whatever its interval (stated as 'too few series'). Adjacent bands of the same class are merged into a zone. Zones file: list of {lo, hi, band, lean, lift, lo95, hi95, n_series}; band names for E229d: INACTIVE-LEANING -> LOW, UNCERTAIN -> MID, ACTIVE-LEANING -> WINDOW; the top zone is closed at the cap 5.45 and everything above is ABOVE-CAP (not predicted). The zone file is a CANDIDATE: E229d uses it only with --zones.
PART 2, THE CUT-OFF (nested): single threshold t in {3.0, 3.25, ..., 5.0}: score = logP >= t. For each evaluation series held out in turn, t is chosen on the OTHER evaluation series (each series weighted equally) by balanced accuracy of 'logP >= t' for A vs I; the held-out series is scored with that t and with the fixed t = 4.0. Reported: the chosen t per held-out series (median, range), mean held-out balanced accuracy of the nested choice and of the fixed 4.0, and the series bootstrap interval of their difference. Reading (declared): CUT-OFF 4.0 CONFIRMED if the median chosen t is within +-0.25 of 4.0 and (nested - fixed 4.0) >= -0.02; otherwise MOVE TO <median chosen t> is reported (never applied automatically).
PART 3 (after the lab, command fit): on the evaluable compounds of the package, hit rate per zone with Wilson 95 % intervals, and a logistic fit of HIT on logP (bootstrap 2,000: slope with 95 % interval; logP at which the fitted probability equals the overall hit rate with its interval). Descriptive; the zones are replaced by the fitted ones only by a new declaration. HIT = EC50 <= 10 uM in both runs and parental_active == 0.
Predictions (mine, blind): (1) Part 1 classes: <3 INACTIVE-LEANING, 3-4 INACTIVE-LEANING (lower confidence) or UNCERTAIN, 4-5 and >=5 ACTIVE-LEANING, with the 3-4 band INACTIVE-LEANING at 50 %; (2) CUT-OFF 4.0 CONFIRMED 55 %, MOVE 45 %, with the median chosen t between 3.5 and 4.5 at 80 %; (3) nested mean balanced accuracy of the chosen threshold below 0.65 (75 %); (4) Part 3 slope positive with the interval excluding 0 (40 %).
Caveats: the A/I labels are the literature's (authors' inactives are often polar pharmacophore breaks), so the lift is a RELATIVE preference for lipophilic compounds inside a series, not a probability that a vendor compound is a hit (pooled labelled share of A at logP 4-5 is about 88 %); the zones calibrate direction and step, the absolute hit probability comes only from Part 3; 11 evaluation series.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # Post_CRO: make the scripts\ modules importable from Post_CRO\
for _d in (_pl.Path(__file__).resolve().parent, _pl.Path(__file__).resolve().parent.parent / "scripts"):
    if _d.is_dir() and str(_d) not in _sys.path: _sys.path.insert(0, str(_d))
import argparse, json
import numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen
from rdkit.Chem.inchi import MolToInchiKey
from scipy.optimize import minimize

from chem_utils import standardize
from e217_trend_shape_and_selection_rule import ORD, MERGE

RDLogger.DisableLog("rdApp.*")
R = Path("reports")
UB = 5.45
EDGES = [(-99, 2, "<2"), (2, 3, "2-3"), (3, 4, "3-4"), (4, 5, "4-5"), (5, UB, "5-5.45")]
NAME = {"INACTIVE-LEANING": "LOW", "UNCERTAIN": "MID", "ACTIVE-LEANING": "WINDOW"}

def boot(v, rng, n):
    v = np.asarray(v, float)
    if len(v) == 0: return (np.nan, np.nan, np.nan)
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def load():
    fn = R / "all_extractions_combined.csv"
    if not fn.exists(): raise SystemExit("reports\\all_extractions_combined.csv not found")
    raw = pd.read_csv(fn, dtype=str, keep_default_na=False)
    raw = raw[raw["label"].isin(ORD) & (raw["source"] != "KNOPP_US9481653")]
    raw["series"] = raw["source"].map(lambda s_: MERGE.get(s_, s_))
    recs = []
    for sr, lb, s_ in zip(raw["series"], raw["label"], raw["smiles"]):
        m_ = standardize(s_)
        if m_ is not None: recs.append((sr, lb, Chem.MolToSmiles(m_), MolToInchiKey(m_)[:14]))
    d = pd.DataFrame(recs, columns=["series", "label", "smiles", "key"])
    size = d.groupby("series").size()
    owner = d.assign(sz=d["series"].map(size)).sort_values("sz", ascending=False).drop_duplicates("key").set_index("key")["series"]
    d = d[d["series"] == d["key"].map(owner)]
    ls = d.groupby(["series", "key"])["label"].agg(lambda x: set(x))
    conf = {(s_, k_) for (s_, k_), v_ in ls.items() if len(v_) > 1}
    d = d[[(s_, k_) not in conf for s_, k_ in zip(d["series"], d["key"])]].drop_duplicates(["series", "key"]).reset_index(drop=True)
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    for c_ in "AGI":
        if c_ not in cnt.columns: cnt[c_] = 0
    elig = [s_ for s_ in cnt.index if cnt.loc[s_, "A"] >= 5 and cnt.loc[s_, "I"] >= 5]
    d["logp"] = [Crippen.MolLogP(Chem.MolFromSmiles(s_)) for s_ in d["smiles"]]
    return d, elig

def cmd_retro(a):
    res_f = R / "e231_result.json"
    if res_f.exists() and not a.force_rescore: raise SystemExit("reports\\e231_result.json exists: E231 already ran (--force-rescore needs a logged reason)")
    d, elig = load(); rng = np.random.default_rng(231)
    print(f"labelled compounds {len(d)}; evaluation series ({len(elig)}): " + ", ".join(elig))
    ev = d[d["series"].isin(elig) & (d["label"] != "G")].copy(); ev["A"] = (ev["label"] == "A").astype(int)
    bands = []
    for lo, hi, nm in EDGES:
        lifts = []
        for s_ in elig:
            x = ev[ev["series"] == s_]; b = x[(x["logp"] >= lo) & (x["logp"] < hi)]
            if len(b) >= 4: lifts.append(float(b["A"].mean() - x["A"].mean()))
        m, l, h = boot(lifts, rng, a.n_boot)
        if len(lifts) < 3: lean = "UNCERTAIN"
        else: lean = "ACTIVE-LEANING" if l > 0 else ("INACTIVE-LEANING" if h < 0 else "UNCERTAIN")
        bands.append(dict(lo=lo, hi=hi, name=nm, lift=m, lo95=l, hi95=h, n_series=len(lifts), lean=lean, note="too few series" if len(lifts) < 3 else ""))
        print(f"  band {nm:7s}: lift {m:+.3f} [{l:+.3f}, {h:+.3f}] over {len(lifts)} series -> {lean} {('(too few series)' if len(lifts) < 3 else '')}")
    zones = []
    for b in bands:
        if zones and zones[-1]["lean"] == b["lean"]:
            zones[-1]["hi"] = b["hi"]; zones[-1]["bands"].append(b["name"])
        else:
            zones.append(dict(lo=b["lo"], hi=b["hi"], lean=b["lean"], band=NAME[b["lean"]], bands=[b["name"]]))
    for z in zones:
        bb = [b for b in bands if b["name"] in z["bands"]]
        z["lift"] = float(np.nanmean([b["lift"] for b in bb])); z["n_series_min"] = min(b["n_series"] for b in bb)
    (R / "e231_logp_zones.json").write_text(json.dumps(dict(cap=UB, zones=zones), indent=1))
    print("zones:", [(round(z["lo"], 2) if z["lo"] > -90 else "-inf", z["hi"], z["lean"]) for z in zones])
    grid = np.arange(3.0, 5.01, 0.25); per = {}
    for s_ in elig:
        x = ev[ev["series"] == s_]; per[s_] = (x["logp"].values, x["A"].values)
    def bacc(lp, y, t):
        pred = lp >= t; tpr = pred[y == 1].mean() if (y == 1).any() else np.nan; tnr = (~pred[y == 0]).mean() if (y == 0).any() else np.nan
        return 0.5 * (tpr + tnr)
    chosen, nest, fix = {}, [], []
    for s_ in elig:
        sc = [np.nanmean([bacc(*per[o], t) for o in elig if o != s_]) for t in grid]
        t = float(grid[int(np.nanargmax(sc))]); chosen[s_] = t
        nest.append(bacc(*per[s_], t)); fix.append(bacc(*per[s_], 4.0))
    nest, fix = np.array(nest), np.array(fix); diff = nest - fix
    dm, dl, dh = boot(diff, rng, a.n_boot); med = float(np.median(list(chosen.values())))
    print(f"PART 2: chosen t per held-out series {chosen}; median {med:.2f}; nested balanced accuracy {np.nanmean(nest):.3f}, fixed 4.0 {np.nanmean(fix):.3f}; difference {dm:+.3f} [{dl:+.3f}, {dh:+.3f}]")
    verdict = "CUT-OFF 4.0 CONFIRMED" if (abs(med - 4.0) <= 0.25 and dm >= -0.02) else f"MOVE TO {med:.2f} (reported, not applied)"
    print("READING:", verdict)
    res_f.write_text(json.dumps(dict(series=elig, bands=bands, zones=zones, chosen_t=chosen, median_t=med, nested_bacc=float(np.nanmean(nest)), fixed4_bacc=float(np.nanmean(fix)), diff=[dm, dl, dh], verdict=verdict), indent=1, default=str))
    print("written reports\\e231_logp_zones.json and e231_result.json; to use the zones: e229d predict --package e229e --zones reports\\e231_logp_zones.json")

def num(x):
    x = str(x).strip()
    if x.startswith(">"): return 999.0
    try: return float(x)
    except ValueError: return np.nan

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; dd = 1 + z * z / n; c = (p + z * z / (2 * n)) / dd; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
    return (round(c - h, 3), round(c + h, 3))

def logit_fit(x, y):
    x = (x - 4.0)
    f = lambda w: -np.sum(y * (w[0] + w[1] * x) - np.log1p(np.exp(w[0] + w[1] * x))) + 1e-3 * w[1] ** 2
    return minimize(f, [0.0, 0.0], method="BFGS").x

def cmd_fit(a):
    out = R / f"e231_fit_{a.package}_{a.tag}.json"
    if out.exists(): raise SystemExit(f"{out} exists; use another --tag")
    m = pd.read_csv(R / f"{a.package}_master.csv", dtype={"blind_id": str}); lab = pd.read_csv(a.results, dtype={"blind_id": str}, keep_default_na=False)
    lab["blind_id"] = lab["blind_id"].str.strip(); d = m.merge(lab, on="blind_id", how="left")
    d["r1"] = d["ec50_uM_run1"].map(num); d["r2"] = d["ec50_uM_run2"].map(num); d["par"] = pd.to_numeric(d["parental_active"], errors="coerce")
    ok = d["r1"].notna() & d["par"].notna()
    if "purity_pct" in d.columns: ok &= ~(pd.to_numeric(d["purity_pct"], errors="coerce") < 85)
    ev = d[ok].copy(); ev["HIT"] = ((ev["r1"] <= 10) & (ev["r2"] <= 10) & (ev["par"] == 0)).astype(int)
    zf = R / "e231_logp_zones.json"; zones = json.loads(zf.read_text())["zones"] if zf.exists() else [dict(lo=-99, hi=4.0, band="LOW"), dict(lo=4.0, hi=UB, band="WINDOW")]
    res = dict(tag=a.tag, package=a.package, n_evaluable=int(len(ev)), n_hits=int(ev["HIT"].sum()), zones=[])
    for z in zones:
        s = ev[(ev["logP"] >= z["lo"]) & (ev["logP"] < z["hi"] + (1e-9 if z["hi"] >= UB else 0))]
        k, n = int(s["HIT"].sum()), int(len(s)); res["zones"].append(dict(lo=z["lo"], hi=z["hi"], band=z["band"], hits=f"{k}/{n}", wilson=wilson(k, n)))
        print(f"  zone {z['lo']:.2f}-{z['hi']:.2f} ({z['band']}): hits {k}/{n}, Wilson {wilson(k, n)}")
    x, y = ev["logP"].values.astype(float), ev["HIT"].values.astype(float)
    if y.sum() >= 3 and y.sum() < len(y):
        rng = np.random.default_rng(231); w0 = logit_fit(x, y); sl, cr = [], []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if y[i].sum() in (0, len(i)): continue
            w = logit_fit(x[i], y[i]); sl.append(w[1])
            if abs(w[1]) > 1e-6: cr.append(4.0 + (np.log(y[i].mean() / (1 - y[i].mean())) - w[0]) / w[1])
        res["logistic"] = dict(slope=float(w0[1]), slope_ci=[float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))], logp_at_overall_rate=float(4.0 + (np.log(y.mean() / (1 - y.mean())) - w0[0]) / w0[1]) if abs(w0[1]) > 1e-6 else None, logp_ci=[float(np.percentile(cr, 2.5)), float(np.percentile(cr, 97.5))] if cr else None)
    else:
        res["logistic"] = "NOT EVALUABLE (< 3 hits)"
    print(json.dumps(res, indent=1, default=str)); out.write_text(json.dumps(res, indent=1, default=str)); print(f"written {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("retro"); r.add_argument("--n-boot", type=int, default=5000); r.add_argument("--force-rescore", action="store_true")
    f = sp.add_parser("fit"); f.add_argument("--results", required=True); f.add_argument("--tag", required=True); f.add_argument("--package", default="e229e", choices=["e229", "e229e"])
    a = ap.parse_args(); cmd_retro(a) if a.cmd == "retro" else cmd_fit(a)
