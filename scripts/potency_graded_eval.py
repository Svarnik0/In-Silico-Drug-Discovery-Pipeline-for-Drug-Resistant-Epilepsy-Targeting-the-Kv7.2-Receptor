#!/usr/bin/env python
"""
E93: does training on GRADED screen information (instead of a hit / non-hit label) make the model rank potency? Declared in docs/experiment_log.md BEFORE it is run.
Training (dev HTS only): REG = gradient-boosted regression on the primary-screen potentiator B-score ratio of AID 2239; ORD = ordinal model (Frank-Hall: three boosted classifiers for tier >= 1, >= 2, >= 3, score = sum of probabilities); BIN = the first of those classifiers (tier >= 1 versus 0), same rows and hyperparameters, as the binary control.
Tiers: 0 primary inactive; 1 primary active not confirmed (failed or never retested in 2287); 2 confirmed (2287 active, parental 2282 not active) with 2287 'Percentage' below the dev-confirmed median; 3 confirmed with Percentage >= that median. Parental-active primary actives (2282) are dropped from all training.
Evaluation: (1) the 12 E87 ChEMBL potency groups (per-assay Spearman rho, models + BAG8/C2/B0/NN from the existing pipeline); (2) in-screen graded test on non-dev compounds; (3) no-harm check on hit recognition; (4) descriptive literature panels with printed potencies.
Usage: python scripts/potency_graded_eval.py [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from analog_ranking_suite import build_scorer, load_chembl, mean_boot, std_smiles, to_uM, MIN_GROUP, MIN_RANGE, MIN_GROUPS
from artefact_rules_eval import butina_labels
from common import DIRS, ensure_directories
from pubchem_kcnq2_fetch import outcome, per_cid, table
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, matrix

RDLogger.DisableLog("rdApp.*")
HGB = dict(learning_rate=0.1, max_iter=300, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=SEED)
GMODELS = ["REG", "ORD", "BIN"]
REF = ["BAG8", "B0", "NN"]
MODELS = GMODELS + REF


def canon(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m is not None else None


def spear(y, p):
    return float(spearmanr(y, p)[0]) if np.std(p) > 0 and np.std(y) > 0 else 0.0


def load_screen(ext):
    raw = table(2239, ext)
    raw["out"] = outcome(raw)
    raw["cid"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["cid"]).drop_duplicates("cid").reset_index(drop=True)
    raw["cid"] = raw["cid"].astype(int)
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    rc = [c for c in raw.columns if "ratio" in c.lower()]
    if not rc:
        raise SystemExit(f"no potentiator ratio column in AID 2239: {list(raw.columns)}")
    raw["ratio"] = pd.to_numeric(raw[rc[0]], errors="coerce")
    print(f"AID 2239 ratio column: {rc[0]}; non-missing {int(raw['ratio'].notna().sum())}")
    t87 = table(2287, ext)
    pc = [c for c in t87.columns if "percent" in c.lower()]
    cc = [c for c in t87.columns if c.upper() == "PUBCHEM_CID"][0]
    t87["cid"] = pd.to_numeric(t87[cc], errors="coerce")
    t87[pc[0]] = pd.to_numeric(t87[pc[0]], errors="coerce")
    pct = t87.dropna(subset=["cid"]).assign(cid=lambda d: d["cid"].astype(int)).groupby("cid")[pc[0]].mean()
    o87, o82 = per_cid(t87), per_cid(table(2282, ext))
    raw["r87"] = raw["cid"].map(o87)
    raw["r82"] = raw["cid"].map(o82)
    raw["pct87"] = raw["cid"].map(pct)
    return raw, smi_col


def assign_tier(raw, dev_cids):
    out = raw["out"]
    art = raw["r82"].eq("active")
    conf = out.eq("active") & raw["r87"].eq("active") & ~art
    med = float(raw.loc[conf & raw["cid"].isin(dev_cids), "pct87"].median())
    tier = np.full(len(raw), -1, int)
    tier[out.eq("inactive").to_numpy()] = 0
    act = out.eq("active")
    tier[(act & ~art & ~conf).to_numpy()] = 1
    tier[(conf & (raw["pct87"] < med)).to_numpy()] = 2
    tier[(conf & (raw["pct87"] >= med)).to_numpy()] = 3
    tier[(conf & raw["pct87"].isna()).to_numpy()] = 2
    return tier, med


def fit_graded(X, tier, ratio, quick, rng):
    m = tier >= 0
    if quick:
        neg = np.where(m & (tier == 0))[0]
        keep = np.concatenate([np.where(m & (tier > 0))[0], rng.choice(neg, min(len(neg), 30000), replace=False)])
        m = np.zeros(len(tier), bool)
        m[keep] = True
    par = dict(HGB)
    if quick:
        par["max_iter"] = 60
    clfs = {}
    for k in (1, 2, 3):
        yk = (tier[m] >= k).astype(int)
        print(f"   ordinal classifier tier >= {k}: {int(yk.sum())} positives of {len(yk)}")
        clfs[k] = HistGradientBoostingClassifier(class_weight="balanced", **par).fit(X[m], yk)
    mr = m & ~np.isnan(ratio)
    lo, hi = np.nanpercentile(ratio[mr], [0.1, 99.9])
    reg = HistGradientBoostingRegressor(**par).fit(X[mr], np.clip(ratio[mr], lo, hi))
    print(f"   regression on ratio: {int(mr.sum())} rows, winsorised to [{lo:.2f}, {hi:.2f}]")
    return reg, clfs


def predict_graded(reg, clfs, Xp):
    p = {k: c.predict_proba(Xp)[:, 1] for k, c in clfs.items()}
    return {"REG": reg.predict(Xp), "ORD": p[1] + p[2] + p[3], "BIN": p[1]}


def parse_potency(txt, kind):
    t = str(txt)
    if re.search(r"[<>]", t):
        return np.nan
    if kind == "slope":
        m = re.search(r"slope\s+([0-9]*\.?[0-9]+)", t)
        return float(m.group(1)) if m else np.nan
    m = re.search(r"([0-9]*\.?[0-9]+)\s*(nM|uM|µM)", t)
    if not m:
        return np.nan
    uM = to_uM(m.group(1), m.group(2))
    return 6 - np.log10(uM) if uM and uM > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    rng = np.random.default_rng(SEED)
    raw, smi_col = load_screen(ext)
    sp = pd.read_csv(P_ / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    cidc = [c for c in dev.columns if c.lower() in ("cid", "pubchem_cid")]
    if cidc:
        dev["cid"] = pd.to_numeric(dev[cidc[0]], errors="coerce")
        print(f"dev rows matched to AID 2239 by {cidc[0]}")
    else:
        print("hts_split.csv has no CID column; matching dev rows to AID 2239 by canonical SMILES (this takes a few minutes)")
        with Pool(a.workers) as pool:
            cs = pool.map(canon, list(raw[smi_col]), chunksize=2000)
        mp = {}
        for c, i in zip(cs, raw["cid"]):
            if c and c not in mp:
                mp[c] = i
        dev["cid"] = [mp.get(canon(s)) if isinstance(s, str) else None for s in dev["smiles_std"]]
    match = float(dev["cid"].notna().mean())
    print(f"dev rows matched to a screen compound: {int(dev['cid'].notna().sum())}/{len(dev)} ({100 * match:.1f} %)")
    if match < 0.90:
        raise SystemExit(f"match rate {100 * match:.1f} % < 90 %: stop (gate). dev columns: {list(dev.columns)}")
    dev = dev.dropna(subset=["cid"]).reset_index(drop=True)
    dev["cid"] = dev["cid"].astype(int)
    tier_all, med = assign_tier(raw, set(dev["cid"]))
    rt = raw.assign(tier=tier_all).set_index("cid")
    dev["tier"] = dev["cid"].map(rt["tier"]).fillna(-1).astype(int)
    dev["ratio"] = dev["cid"].map(rt["ratio"])
    print(f"dev-confirmed median 2287 Percentage {med:.1f}; dev tiers: {dev['tier'].value_counts().sort_index().to_dict()} (-1 = dropped: artefact or inconclusive)")
    ct = pd.crosstab(dev["label"], dev["tier"])
    print("dev label (hts_split) by tier:\n" + ct.to_string())

    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    print("\nfitting graded models on the dev HTS")
    reg, clfs = fit_graded(X, dev["tier"].to_numpy(), dev["ratio"].to_numpy(float), a.quick, rng)
    scorer, devset = build_scorer(R, P_, a.workers, a.quick)

    def score_all(smiles):
        smiles = list(smiles)
        cc, dd = compute_features(smiles, a.workers)
        Xp = matrix(cc, dd, keep)
        s = predict_graded(reg, clfs, Xp)
        s.update(scorer(smiles))
        return s

    # ---------------------------------------------------------------- 1. ChEMBL potency groups
    d = load_chembl(R)
    d["in_dev"] = d["std"].isin(devset)
    cnt = d.groupby("assay_chembl_id")["molecule_chembl_id"].nunique()
    d = d[d["assay_chembl_id"].map(cnt) >= 3]
    ev = d[~d["in_dev"]]
    g = ev.groupby("assay_chembl_id").agg(n=("pEC50", "size"), rng=("pEC50", lambda s: s.max() - s.min()), doc=("document_chembl_id", "first")).reset_index()
    g = g[(g["n"] >= MIN_GROUP) & (g["rng"] >= MIN_RANGE)]
    print(f"\n[1] ChEMBL potency groups: {len(g)} in {g['doc'].nunique()} documents")
    uniq = sorted(set(ev[ev["assay_chembl_id"].isin(g["assay_chembl_id"])]["std"]))
    S = score_all(uniq)
    sc = {k: dict(zip(uniq, v)) for k, v in S.items()}
    rows = []
    for assay in g["assay_chembl_id"]:
        e = ev[ev["assay_chembl_id"] == assay].drop_duplicates("std")
        y = e["pEC50"].to_numpy()
        r = {"assay": assay, "n": len(y)}
        for m in MODELS:
            r[m] = spear(y, np.array([sc[m][s] for s in e["std"]]))
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(R / "e93_potency_groups.csv", index=False)
    print("   per-assay Spearman rho: assay n | " + " ".join(f"{m:>6s}" for m in MODELS))
    for _, r in res.iterrows():
        print(f"   {r['assay']} {int(r['n']):3d} | " + " ".join(f"{r[m]:+.2f}" for m in MODELS))
    mean, ci, boots = mean_boot(res[MODELS].to_numpy(), a.n_boot, rng)
    ix = {m: i for i, m in enumerate(MODELS)}
    print(f"   equal-weight mean rho over {len(res)} groups (bootstrap over groups)")
    for m in MODELS:
        print(f"   {m:5s} {mean[ix[m]]:+.3f} [{ci[0][ix[m]]:+.3f}, {ci[1][ix[m]]:+.3f}]")
    g1 = {}
    for m in ("REG", "ORD"):
        for ref in ("B0", "BIN", "BAG8"):
            diff = boots[:, ix[m]] - boots[:, ix[ref]]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            print(f"   {m} - {ref}: {mean[ix[m]] - mean[ix[ref]]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        g1[m] = len(res) >= MIN_GROUPS and mean[ix[m]] >= 0.30 and ci[0][ix[m]] > 0 and (mean[ix[m]] - mean[ix["B0"]]) >= 0.05 and (mean[ix[m]] - mean[ix["BIN"]]) >= 0.05

    # ---------------------------------------------------------------- 2./3. in-screen graded test and hit-recognition check
    print("\n[2] in-screen test on non-dev compounds (E78 groups)")
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "H_art", "R"])].reset_index(drop=True)
    S2 = score_all(list(s78["smi"]))
    for m in MODELS:
        s78[m] = S2[m]
    s78["pct87"] = s78["cid"].astype(int).map(raw.set_index("cid")["pct87"])
    s78["ratio"] = s78["cid"].astype(int).map(raw.set_index("cid")["ratio"])
    mols = [Chem.MolFromSmiles(x) for x in s78["smi"]]
    lab = butina_labels(mols)
    cl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in cl}
    Pm = (s78["group"] == "P").to_numpy() & s78["pct87"].notna().to_numpy()
    print(f"   within non-dev P with a 2287 Percentage (n {int(Pm.sum())}): Spearman rho of each model with Percentage (cluster bootstrap)")
    g2 = {}
    for m in MODELS:
        v = s78[m].to_numpy(float)
        yv = s78["pct87"].to_numpy(float)
        r0 = spear(yv[Pm], v[Pm])
        bs = []
        for _ in range(min(a.n_boot, 2000)):
            ixb = np.concatenate([mem[c] for c in rng.choice(cl, len(cl))])
            ixb = ixb[Pm[ixb]]
            bs.append(spear(yv[ixb], v[ixb]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        g2[m] = (r0, lo, hi)
        print(f"   {m:5s} {r0:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    Am = (s78["group"].isin(["P", "H_art"])).to_numpy() & s78["ratio"].notna().to_numpy()
    print(f"   descriptive: within non-dev P and H_art (primary actives, n {int(Am.sum())}) rho with the 2239 ratio: " + ", ".join(f"{m} {spear(s78.loc[Am, 'ratio'].to_numpy(float), s78.loc[Am, m].to_numpy(float)):+.3f}" for m in MODELS))
    print("   hit recognition (AUC, non-dev): P vs R | P vs H_art (P positive)")
    g3 = {}
    for m in MODELS:
        pr = s78[s78["group"].isin(["P", "R"])]
        ph = s78[s78["group"].isin(["P", "H_art"])]
        a1 = roc_auc_score((pr["group"] == "P").astype(int), pr[m])
        a2 = roc_auc_score((ph["group"] == "P").astype(int), ph[m])
        g3[m] = a1
        print(f"   {m:5s} {a1:.3f} | {a2:.3f}")

    # ---------------------------------------------------------------- 4. literature panels, descriptive
    print("\n[4] descriptive literature panels with printed potencies (compounds in dev removed; no gate)")
    panels = [("Liu 2019 EC2x", "e77a_liu_compounds.csv", "pot"), ("ML213 2011", "e75b_ml213_compounds.csv", "pot"), ("Amato 2011 EC50", "e77b_amato_compounds.csv", "pot"), ("Musella 2022 slope", "e81_musella_compounds.csv", "slope")]
    prow = []
    for name, f, kind in panels:
        pdf = pd.read_csv(R / f)
        pdf["y"] = [parse_potency(t, kind) for t in pdf["value_printed"]]
        pdf["std"] = [std_smiles(x) for x in pdf["smiles"]]
        pdf = pdf.dropna(subset=["y", "std"]).drop_duplicates("std")
        n0 = len(pdf)
        pdf = pdf[~pdf["std"].isin(devset)]
        if len(pdf) < 6 or pdf["y"].nunique() < 4:
            print(f"   {name}: {len(pdf)} usable compounds ({n0} before the dev-overlap removal): skipped")
            continue
        S4 = score_all(list(pdf["std"]))
        r = {m: spear(pdf["y"].to_numpy(float), S4[m]) for m in MODELS}
        prow.append({"panel": name, "n": len(pdf), **r})
        print(f"   {name:20s} n {len(pdf):3d} | " + " ".join(f"{m} {r[m]:+.2f}" for m in MODELS))
    pd.DataFrame(prow).to_csv(R / "e93_panels.csv", index=False)

    # ---------------------------------------------------------------- readings
    nh = all(g3[m] >= g3["BIN"] - 0.02 for m in ("REG", "ORD"))
    g2ok = {m: g2[m][0] >= 0.20 and g2[m][1] > 0 and g2[m][0] - g2["BIN"][0] >= 0.05 for m in ("REG", "ORD")}
    print("\n== PRE-DECLARED READINGS (E93), descriptive; nothing adopted ==")
    print(f"   G1 graded model ranks ChEMBL potency (mean rho >= 0.30, lower bound > 0, >= B0 + 0.05 and >= BIN + 0.05): REG {g1['REG']}, ORD {g1['ORD']}  ({len(res)} groups{'' if len(res) >= MIN_GROUPS else ', < 8: descriptive'})")
    print(f"   G2 graded model orders strength among confirmed non-dev openers (rho with 2287 Percentage >= 0.20, lower > 0, >= BIN + 0.05): REG {g2ok['REG']}, ORD {g2ok['ORD']}")
    print(f"   G3 no harm to hit recognition (P vs R AUC of REG and ORD each >= BIN - 0.02): {nh}  (BIN {g3['BIN']:.3f}, REG {g3['REG']:.3f}, ORD {g3['ORD']:.3f})")
    print(f"   OVERALL 'graded training makes the model rank potency': {(g1['REG'] or g1['ORD']) and nh}")


if __name__ == "__main__":
    main()
