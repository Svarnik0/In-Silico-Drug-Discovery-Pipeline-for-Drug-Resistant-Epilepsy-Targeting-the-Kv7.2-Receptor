#!/usr/bin/env python
"""
E229e (declared in docs/experiment_log.md BEFORE it is run; user: "top 100 compounds ... including the appropriate amount of controls"): ALTERNATIVE ROUND-1 PACKAGE = the top 100 eligible vendor compounds by rank_best + 50 matched controls (150 compounds), instead of the E229 stratified design (20 HIGH/LOW pairs + 20 controls). Does NOT touch e229_* files or the production models; no gate moves; nothing is adopted as a model. Send to a vendor/CRO ONLY e229e_order_sheet.csv and e229e_assay_spec.md.

COMMANDS
  build    python scripts\\e229e_top100_package.py build [--n-model N] [--n-control M] [--max-per-cluster K] [--force]
           N = number of top eligible compounds (default 100); M = controls (default N // 2; the power table below suggests M = N when money allows); K > 0 caps the number of compounds per Tanimoto >= 0.40 neighbourhood (default 0 = literal top N; a declared option, changes only which rows fill the model arm). Refuses to overwrite an existing package (blind ids would change) unless --force.
  readout  python scripts\\e229e_top100_package.py readout --results LAB.csv --tag TAG       (LAB.csv columns as E229: blind_id, ec50_uM_run1, ec50_uM_run2, parental_active, optional purity_pct; refuses to overwrite a tag)

DESIGN (fixed here)
 Universe: reports\\phase3_table_newC2.csv sorted by rank_best. ELIGIBLE = n_flags == 0 (if the column exists) AND Crippen logP <= 5.45 (the E217/E219 cap: above it is outside the labelled range and the safety window). MODEL ARM = the first n-model eligible rows (default 100); no cluster filter (redundancy is REPORTED: Butina 0.40 clusters, largest cluster share), no hand edits; an unavailable compound is replaced by the next eligible row in rank order (logged).
 CONTROL ARM (default 50 = 1:2 to the model arm): eligible rows with rank_best > 1000, Tanimoto (Morgan r2, 2048) < 0.40 to every model compound, matched one-to-one to a randomly drawn half of the model arm (seed 230) by logP and heavy atoms (nearest by |dlogP|/0.5 + |dHA|/2 within |dlogP| <= 0.5 and |dHA| <= 2; a model compound with no match is skipped and the next drawn). Balance (SMD of logP, HA, MW) is printed.
 Blind ids R2-001..R2-150, shuffled (seed 230). Written: reports\\e229e_master.csv (PRIVATE), e229e_order_sheet.csv (blind_id, smiles, mg_requested 5, vendor_catalog_id), e229e_assay_spec.md (the E229 spec with the compound count changed; if reports\\e229_assay_spec.md is absent a short spec is written), e229e_results_TEMPLATE.csv.
 Why 50 controls: exact power of the one-sided Fisher test (alpha 0.10), 100 model compounds: control hit rate 2 % vs model 10 % / 15 % / 25 %: 40 controls 0.56 / 0.86 / 1.00; 50 controls 0.66 / 0.92 / 1.00; 100 controls 0.82 / 0.98 / 1.00; (control 5 %: 50 controls 0.31 / 0.65 / 0.97). The E229 design (40 vs 20) has 0.14 / 0.42 / 0.85 for the same scenarios. The cost is 150 compounds against 60.
READINGS (after the lab; HIT = EC50 <= 10 uM in BOTH runs AND parental_active == 0; evaluable: run 1 and a parental result present, purity >= 85 % if given)
 R1 MODEL ENRICHED OVER CONTROLS if model hit rate > control hit rate with one-sided Fisher p <= 0.10 (all hits, and separately LE-qualified hits, LE = 1.37 x (6 - log10 EC50_geomean_uM) / HA >= 0.30); first prospective hit rate = model hits / evaluable with Wilson 95 %.
 R2 RANK WITHIN THE MODEL ARM: AUC of (-rank_best) vs HIT inside the model arm (bootstrap 5,000); informative only if >= 5 hits.
 R3 logP WITHIN THE MODEL ARM: hit rate logP >= 4.0 vs < 4.0 (one-sided Fisher 0.10) and AUC of logP vs HIT.
Predictions (mine, blind): (1) the 100 model compounds fall in <= 60 Butina clusters (70 %) and the largest cluster has >= 6 members (65 %); (2) at least 45 controls matched within the calipers (75 %); (3) model hit rate <= 10 % (70 %); (4) R1 for all hits ENRICHED 45 % / not enriched 55 %; (5) R2 AUC within the model arm between 0.40 and 0.60 (60 %).
Caveats: no pairing, so the E219 logP-trend test is NOT part of this design (R3 is descriptive inside the model arm); top-100 compounds are redundant by chemotype, so hits are correlated within clusters (clustered hits are reported, the Fisher test treats compounds as independent: optimistic); 150 compounds cost about 2.5 times the E229 package; the controls are model-disfavoured compounds matched on size and logP only.
"""
import sys as _sys, pathlib as _pl  # Post_CRO: make the scripts\ modules importable from Post_CRO\
for _d in (_pl.Path(__file__).resolve().parent, _pl.Path(__file__).resolve().parent.parent / "scripts"):
    if _d.is_dir() and str(_d) not in _sys.path: _sys.path.insert(0, str(_d))
import argparse, json
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import fisher_exact, mannwhitneyu
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
UB, SEED = 5.45, 230
R = Path("reports")

def prep():
    t = pd.read_csv(R / "phase3_table_newC2.csv").sort_values("rank_best").reset_index(drop=True)
    sm, keep = [], []
    for i, s in enumerate(t["smiles"]):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            sm.append(Chem.MolToSmiles(m)); keep.append(i)
    t = t.iloc[keep].reset_index(drop=True); t["smi_std"] = sm
    ms = [Chem.MolFromSmiles(s) for s in sm]
    t["logP"] = [Crippen.MolLogP(m) for m in ms]; t["HA"] = [m.GetNumHeavyAtoms() for m in ms]; t["MW"] = [Descriptors.MolWt(m) for m in ms]
    nf = pd.to_numeric(t["n_flags"], errors="coerce").fillna(99) if "n_flags" in t.columns else pd.Series(0, index=t.index)
    t["eligible"] = (nf == 0) & (t["logP"] <= UB)
    return t

def fps(smis):
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return [g.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis]

def butina(f, thr=0.40):
    n = len(f); sims = [DataStructs.BulkTanimotoSimilarity(f[i], f) for i in range(n)]
    cl = -np.ones(n, int); order = sorted(range(n), key=lambda i: -sum(1 for x in sims[i] if x >= thr)); c = 0
    for i in order:
        if cl[i] >= 0: continue
        mem = [j for j in range(n) if cl[j] < 0 and sims[i][j] >= thr]; cl[mem] = c; c += 1
    return cl

def smd(a, b):
    return (np.mean(a) - np.mean(b)) / np.sqrt((np.var(a) + np.var(b)) / 2 + 1e-12)

def cmd_build(a):
    for fn in ("e229e_master.csv", "e229e_order_sheet.csv"):
        if (R / fn).exists() and not a.force:
            raise SystemExit(f"{R / fn} already exists: a rebuild changes the blind ids and would invalidate anything already sent. Use --force only if nothing has been sent (and log it).")
    if a.n_control is None:
        a.n_control = a.n_model // 2
    t = prep(); el = t[t["eligible"]].copy()
    if a.max_per_cluster > 0:
        ef = fps(el["smi_std"]); acc, accf = [], []
        for k_ in range(len(el)):
            if len(acc) >= a.n_model: break
            if sum(1 for s_ in DataStructs.BulkTanimotoSimilarity(ef[k_], accf) if s_ >= 0.40) < a.max_per_cluster if accf else True:
                acc.append(k_); accf.append(ef[k_])
        model = el.iloc[acc].copy()
        print(f"max {a.max_per_cluster} per similarity cluster (Tanimoto >= 0.40 to accepted compounds): reached rank_best {model['rank_best'].max():.0f} to fill {len(model)} of {a.n_model} requested")
    else:
        model = el.head(a.n_model).copy()
    model["arm"] = "MODEL"
    cl = butina(fps(model["smi_std"]))
    model["cluster"] = cl; sizes = pd.Series(cl).value_counts()
    print(f"model arm: {len(model)} eligible compounds, rank_best {model['rank_best'].min():.0f}-{model['rank_best'].max():.0f}; Butina 0.40 clusters {len(sizes)}, largest {int(sizes.max())} members ({sizes.max() / len(model):.0%})")
    mfp = fps(model["smi_std"]); pool = el[el["rank_best"] > 1000].copy()
    pfp = fps(pool["smi_std"]); ok = [max(DataStructs.BulkTanimotoSimilarity(f, mfp)) < 0.40 for f in pfp]
    pool = pool[ok].copy(); pfp = [f for f, o in zip(pfp, ok) if o]
    rng = np.random.default_rng(SEED); used = set(); ctrl = []; pairs = []
    for i in rng.permutation(len(model)):
        if len(ctrl) >= a.n_control: break
        m = model.iloc[i]
        d = pool[~pool.index.isin(used)]
        d = d[((d["logP"] - m["logP"]).abs() <= 0.5) & ((d["HA"] - m["HA"]).abs() <= 2)]
        if d.empty: continue
        sc = (d["logP"] - m["logP"]).abs() / 0.5 + (d["HA"] - m["HA"]).abs() / 2
        j = sc.idxmin(); used.add(j); ctrl.append(j); pairs.append(m["smi_std"])
    control = pool.loc[ctrl].copy(); control["arm"] = "CONTROL"; control["cluster"] = -1
    print(f"controls matched: {len(control)} of {a.n_control} requested (pool beyond rank 1000 eligible and dissimilar: {len(pool)})")
    if len(control) >= 2:
        mm = model[model["smi_std"].isin(pairs)]
        print(f"balance (model arm subset matched vs controls): SMD logP {smd(mm['logP'], control['logP']):+.2f}, HA {smd(mm['HA'], control['HA']):+.2f}, MW {smd(mm['MW'], control['MW']):+.2f}; whole model arm logP {model['logP'].mean():.2f} vs controls {control['logP'].mean():.2f}")
    m = pd.concat([model, control], ignore_index=True)
    ids = rng.permutation(len(m)); m["blind_id"] = [f"R2-{k + 1:03d}" for k in ids]
    cols = ["blind_id", "arm", "cluster", "rank_best", "logP", "HA", "MW", "smi_std"] + (["n_flags"] if "n_flags" in m.columns else [])
    m[cols].rename(columns={"smi_std": "smiles"}).sort_values("blind_id").to_csv(R / "e229e_master.csv", index=False)
    o = m[["blind_id", "smi_std"]].rename(columns={"smi_std": "smiles"}).sort_values("blind_id"); o["mg_requested"] = 5; o["vendor_catalog_id"] = ""
    o.to_csv(R / "e229e_order_sheet.csv", index=False)
    pd.DataFrame(columns=["blind_id", "ec50_uM_run1", "ec50_uM_run2", "parental_active", "emax_pct_ref", "purity_pct", "w236l_ec50_uM", "notes"]).to_csv(R / "e229e_results_TEMPLATE.csv", index=False)
    f = R / "e229_assay_spec.md"
    spec = f.read_text(encoding="utf-8") if f.exists() else "# Assay specification: see E229 (file e229_assay_spec.md not found)\n"
    (R / "e229e_assay_spec.md").write_text(spec.replace("60 blinded", f"{len(m)} blinded").replace("e229_order_sheet", "e229e_order_sheet").replace("e229_master", "e229e_master").replace("e229_results_TEMPLATE", "e229e_results_TEMPLATE"), encoding="utf-8")
    print(f"total {len(m)} compounds ({len(model)} model + {len(control)} controls)")
    print("written reports\\e229e_master.csv (KEEP PRIVATE), e229e_order_sheet.csv (send), e229e_assay_spec.md (send), e229e_results_TEMPLATE.csv")

def num(x):
    x = str(x).strip()
    if x.startswith(">"): return 999.0
    try: return float(x)
    except ValueError: return np.nan

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    if y.sum() in (0, len(y)): return np.nan
    return mannwhitneyu(s[y == 1], s[y == 0]).statistic / (y.sum() * (len(y) - y.sum()))

def cmd_readout(a):
    out = R / f"e229e_readout_{a.tag}.json"
    if out.exists(): raise SystemExit(f"{out} exists; use another --tag")
    mst = pd.read_csv(R / "e229e_master.csv", dtype={"blind_id": str})
    lab = pd.read_csv(a.results, dtype={"blind_id": str}, keep_default_na=False); lab["blind_id"] = lab["blind_id"].str.strip()
    d = mst.merge(lab, on="blind_id", how="left")
    d["r1"] = d["ec50_uM_run1"].map(num); d["r2"] = d["ec50_uM_run2"].map(num); d["par"] = pd.to_numeric(d["parental_active"], errors="coerce")
    ok = d["r1"].notna() & d["par"].notna()
    if "purity_pct" in d.columns: ok &= ~(pd.to_numeric(d["purity_pct"], errors="coerce") < 85)
    ev = d[ok].copy(); ev["HIT"] = (ev["r1"] <= 10) & (ev["r2"] <= 10) & (ev["par"] == 0)
    gm = np.sqrt(ev["r1"] * ev["r2"]); ev["LE_HIT"] = ev["HIT"] & (1.37 * (6 - np.log10(gm)) / ev["HA"] >= 0.30)
    res = dict(tag=a.tag, n_design=int(len(d)), n_evaluable=int(len(ev)), not_evaluable=d[~ok]["blind_id"].tolist())
    M, C = ev[ev["arm"] == "MODEL"], ev[ev["arm"] == "CONTROL"]
    for nm, col in (("all hits", "HIT"), ("LE-qualified hits", "LE_HIT")):
        hm, hc = int(M[col].sum()), int(C[col].sum())
        if len(M) and len(C):
            _, p = fisher_exact([[hm, len(M) - hm], [hc, len(C) - hc]], alternative="greater")
            res["R1 " + nm] = dict(model=f"{hm}/{len(M)}", control=f"{hc}/{len(C)}", wilson_model=wilson(hm, len(M)), p=p,
                                  verdict="MODEL ENRICHED OVER CONTROLS" if (hm / len(M) > hc / len(C) and p <= 0.10) else "NOT ENRICHED")
    ym = M["HIT"].astype(int).values
    if ym.sum() >= 5:
        rng = np.random.default_rng(230); s = -M["rank_best"].values; b = []
        for _ in range(5000):
            i = rng.integers(0, len(ym), len(ym)); v = auc(ym[i], s[i])
            if v == v: b.append(v)
        res["R2"] = dict(auc=auc(ym, s), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])])
    else:
        res["R2"] = "NOT EVALUABLE (< 5 hits in the model arm)"
    hi, lo = M[M["logP"] >= 4.0], M[M["logP"] < 4.0]
    if len(hi) and len(lo):
        _, p = fisher_exact([[int(hi["HIT"].sum()), len(hi) - int(hi["HIT"].sum())], [int(lo["HIT"].sum()), len(lo) - int(lo["HIT"].sum())]], alternative="greater")
        res["R3"] = dict(logP_ge4=f"{int(hi['HIT'].sum())}/{len(hi)}", logP_lt4=f"{int(lo['HIT'].sum())}/{len(lo)}", p=p, auc_logP=auc(ym, M["logP"].values))
    ev[ev["HIT"]][["blind_id", "arm", "rank_best", "logP", "HA", "smiles", "r1", "r2"]].to_csv(R / f"e229e_hits_{a.tag}.csv", index=False)
    print(json.dumps(res, indent=1, default=str)); out.write_text(json.dumps(res, indent=1, default=str))
    print(f"written {out} and e229e_hits_{a.tag}.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--n-model", type=int, default=100, help="number of top eligible compounds (model arm)")
    b.add_argument("--n-control", type=int, default=None, help="number of matched controls (default: half of --n-model)")
    b.add_argument("--max-per-cluster", type=int, default=0, help="0 = off (literal top N); k > 0 = accept at most k compounds per Tanimoto >= 0.40 neighbourhood")
    b.add_argument("--force", action="store_true", help="overwrite an existing e229e package (only if nothing has been sent)")
    r = sp.add_parser("readout"); r.add_argument("--results", required=True); r.add_argument("--tag", required=True)
    a = ap.parse_args(); cmd_build(a) if a.cmd == "build" else cmd_readout(a)
