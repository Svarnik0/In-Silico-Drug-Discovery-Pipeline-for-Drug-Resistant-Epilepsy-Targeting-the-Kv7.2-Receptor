#!/usr/bin/env python
"""
E223 stage 2a (declared in docs/experiment_log.md BEFORE it is run): FIRST UNSEEN SERIES = Qian et al., Eur J Med Chem 280 (2024) 116953, flupirtine/retigabine oxygen-linked analogues (compounds 15-38), KCNQ2/3 EC50 in HEK293 (Tables 1-4, user-supplied PDF). Does the within-series ranking (logP; learned models trained on the 11 E216/E222 series) hold on a series that was in no pool, no extraction and no HTS?
Data (fixed here; structures transcribed by me from the printed scheme drawings and checked against the text, no blind verification: simple structures, flagged below): 24 compounds with numeric EC50 (uM): see SERIES in the code. Labels as E216: A = EC50 <= 10 uM (16, 25, 32, 34, 35: 5 compounds), I = EC50 > 10 uM (19 compounds). Flupirtine (1.90 uM, the reference printed in every table) is excluded from the series (it is a known drug in the training data). Printed values 36 (13.55) and 37 (30.32) are identical to 23 and 24 including the SD (13.55 +/- 0.40, 30.32 +/- 2.18 vs 30.32 +/- 3.10): a possible copy error in the paper; the main analysis keeps them, a sensitivity analysis drops them.
Honesty note (declared): I READ THE LABELS before writing this (they are in the tables I read to extract the series) and computed Crippen logP AUC once in the sandbox (0.347, hand check, not a gated result) before declaring; the prediction below is therefore NOT blind for logP. What is fixed in advance and cannot move after seeing the numbers: the arms (E216/E222 definitions unchanged), the models (trained only on the 11 series, not on this one), the readings.
Arms, within-series AUC A vs I (single series, so bootstrap over compounds, stratified, 5,000 draws; AUC and CI printed): LOGP (Crippen, higher = active, as E216), HA (heavy atoms), S_A and S_ORD (HistGradientBoosting specialists of E222, trained on ALL 11 evaluation series plus the other training series, features centred within series), plus the pEC50 Spearman correlation of LOGP, HA and S_ORD over all 24 compounds (descriptive).
Reading 1 (declared): LOGP REPLICATES if AUC >= 0.65 and lower bound > 0.50; LOGP REVERSES if the upper bound < 0.50; otherwise INCONCLUSIVE. Reading 2 (declared): LEARNED ADDS if max(S_A, S_ORD) - LOGP >= 0.10 with paired bootstrap lower bound > 0; LEARNED LOSES if <= -0.10 with upper bound < 0; otherwise NO DIFFERENCE. Reading 3 (declared): update of the pooled logP estimate: the 12-series equal-weight mean AUC of LOGP (11 from reports\\e222_part1_loso.csv + this series) with series bootstrap 5,000, and the number of series above 0.5.
Predictions (mine, partly informed, see the note): LOGP AUC < 0.50 (70 %), so Reading 1 INCONCLUSIVE 45 % / REVERSES 30 % / REPLICATES < 5 %; HA AUC 0.40-0.62; S_ORD or S_A above LOGP (60 %), Reading 2 NO DIFFERENCE 55 %, ADDS 20 %, LOSES 25 %; 12-series mean of LOGP falls to 0.66-0.70.
Caveats: ONE series, 5 actives (the AUC of 5 against 19 has a standard error of about 0.12); one assay and one lab (all compounds from a single paper, HEK293 KCNQ2/3, EC50 reported as 'binding affinity' in the text); the series is retigabine-pocket type (flupirtine analogues), which the pool covers well (many retigabine analogues), so it is NOT a far chemotype: it tests logP, not generalisation to a new scaffold; the bulky/aromatic inactives (19-21, 28-31, 38) make logP point the wrong way for steric reasons, which says the 'step near logP 4' is not a mechanism; structures transcribed from drawings.
Usage: python scripts\\e223b_qian2024_series.py      (needs reports\\all_extractions_combined.csv and reports\\e222_part1_loso.csv; ~2 min)
"""
from __future__ import annotations
import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
ORD = {"I": 0, "G": 1, "A": 2}
MERGE = {"AMATO2011_T1": "AMATO2011", "AMATO2011_T2": "AMATO2011", "AMATO2011_T3": "AMATO2011", "ML213_2011_T1": "ML213_2011", "ML213_2011_T2": "ML213_2011", "BIOHAVEN_WO2023164538": "BIOHAVEN_WO2023164536"}
HGB = dict(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=222)
F = "Nc1ccc(OCc2ccc(F)cc2)nc1"
SERIES = [("15", F + "NC(=O)OCC", 12.06), ("16", F + "NC(C)=O", 1.03), ("17", F + "NC(=O)CC", 13.90), ("18", F + "NC(=O)C(C)C", 18.39),
          ("19", F + "NC(=O)C1CCCCC1", 163.52), ("20", F + "NC(=O)C1CCCC1", 131.48), ("21", F + "NC(=O)c1ccccc1", 98.65), ("22", F + "N1CCCC1=O", 12.68),
          ("23", "Nc1ccc(OCc2ccc(OC)cc2)nc1NC(C)=O", 13.55), ("24", "Nc1ccc(OCc2cccc(OC)c2)nc1NC(C)=O", 30.32), ("25", "Nc1ccc(OCc2ccc(C(F)(F)F)cc2)nc1NC(C)=O", 8.90),
          ("26", "Nc1ccc(OCc2ccc(Cl)c(Cl)c2)nc1NC(C)=O", 10.09), ("27", "Nc1ccc(OCc2ccncc2)nc1NC(C)=O", 35.26), ("28", "Nc1ccc(OCc2ccc3OCOc3c2)nc1NC(C)=O", 128.29),
          ("29", "Nc1ccc(OCc2cccc3ccccc23)nc1NC(C)=O", 217.90), ("30", "Nc1ccc(OCc2ccc3ccccc3c2)nc1NC(C)=O", 188.61), ("31", "Nc1ccc(OCc2ccc(-c3ccccc3)cc2)nc1NC(C)=O", 131.23),
          ("32", "Nc1ccc(OCCc2ccc(F)cc2)nc1NC(C)=O", 9.39), ("33", "Nc1ccc(OC(C)c2ccc(F)cc2)nc1NC(C)=O", 18.88), ("34", "CC(=O)Nc1ccc(OCc2ccc(F)cc2)nc1NC(C)=O", 7.61),
          ("35", "CCOC(=O)Nc1ccc(OCc2ccc(F)cc2)nc1NC(C)=O", 6.19), ("36", "Nc1ccc(OCc2ccc(F)cc2)cc1NC(C)=O", 13.55), ("37", "Nc1ccc(OCc2ccc(F)cc2)cc1NC(=O)C1CC1", 30.32),
          ("38", "Nc1ccc(OCc2ccc(F)cc2)cc1NC(=O)c1ccccc1", 195.61)]
SUSPECT = {"36", "37"}


def centre(X, grp):
    X = np.asarray(X, float).copy()
    for g_ in np.unique(grp):
        ix = grp == g_
        X[ix] = X[ix] - X[ix].mean(axis=0)
    return X


def rd_desc(mols):
    return pd.DataFrame([Descriptors.CalcMolDescriptors(m_) for m_ in mols]).replace([np.inf, -np.inf], np.nan)


def auc(s, y):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else float("nan")


def boot(sc, y, rng, n):
    out = []
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(n):
        ix = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        out.append(auc(sc[ix], y[ix]))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e223b_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e223b_result.json exists: E223b already ran (--force-rescore needs a logged reason)")
    # ---- training data exactly as E222 Part 1 ----
    raw0 = pd.read_csv(R / "all_extractions_combined.csv", dtype=str, keep_default_na=False)
    raw0["series"] = raw0["source"].map(lambda s_: MERGE.get(s_, s_))
    raw = raw0[raw0["label"].isin(ORD) & (raw0["source"] != "KNOPP_US9481653")]
    recs = []
    for sr, lb, s_ in zip(raw["series"], raw["label"], raw["smiles"]):
        m_ = standardize(s_)
        if m_ is not None:
            recs.append((sr, lb, Chem.MolToSmiles(m_), MolToInchiKey(m_)[:14]))
    d = pd.DataFrame(recs, columns=["series", "label", "smiles", "key"])
    size = d.groupby("series").size()
    owner = d.assign(sz=d["series"].map(size)).sort_values("sz", ascending=False).drop_duplicates("key").set_index("key")["series"]
    d = d[d["series"] == d["key"].map(owner)]
    ls = d.groupby(["series", "key"])["label"].agg(lambda x: set(x))
    conf = {(s_, k_) for (s_, k_), v_ in ls.items() if len(v_) > 1}
    d = d[[(s_, k_) not in conf for s_, k_ in zip(d["series"], d["key"])]].drop_duplicates(["series", "key"]).reset_index(drop=True)
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    trn = set(cnt.index[(cnt.get("A", 0) >= 1) & (cnt.get("I", 0) >= 1)])
    d = d[d["series"].isin(trn)].reset_index(drop=True)
    # ---- the new series ----
    ids, smi, ec = [s[0] for s in SERIES], [s[1] for s in SERIES], np.array([s[2] for s in SERIES], float)
    nm = [standardize(s_) for s_ in smi]
    if any(m_ is None for m_ in nm):
        raise SystemExit("a transcribed SMILES failed to parse")
    nkeys = [MolToInchiKey(m_)[:14] for m_ in nm]
    overlap = [i_ for i_, k_ in zip(ids, nkeys) if k_ in set(d["key"])]
    print(f"series compounds {len(ids)}; also present in the training/extraction data (flat key): {overlap}")
    d = d[~d["key"].isin(set(nkeys))].reset_index(drop=True)
    y = (ec <= 10).astype(int)
    print(f"A {int(y.sum())}, I {int((1 - y).sum())}; training compounds {len(d)} in {d['series'].nunique()} series")
    mols_tr = [Chem.MolFromSmiles(s_) for s_ in d["smiles"]]
    RD = rd_desc(mols_tr)
    okc = [c_ for c_ in RD.columns if RD[c_].notna().mean() > 0.99 and RD[c_].std() > 1e-8]
    med = RD[okc].median()
    scl = StandardScaler().fit(RD[okc].fillna(med).to_numpy(float))
    Xtr = np.clip(scl.transform(RD[okc].fillna(med).to_numpy(float)), -6, 6)
    RDn = rd_desc(nm)
    Xte = np.clip(scl.transform(RDn[okc].fillna(med).to_numpy(float)), -6, 6)
    ser, lab = d["series"].to_numpy(), d["label"].to_numpy()
    ordy = np.array([ORD[x] for x in lab], float)
    w = 1.0 / np.sqrt(pd.Series(ser).map(pd.Series(ser).value_counts()).to_numpy())
    Xc = centre(Xtr, ser)
    sa = HistGradientBoostingClassifier(**HGB).fit(Xc, (lab == "A").astype(int), sample_weight=w)
    so = HistGradientBoostingRegressor(**HGB).fit(Xc, centre(ordy[:, None], ser)[:, 0], sample_weight=w)
    Xt = Xte - Xte.mean(axis=0)
    logp = np.array([Crippen.MolLogP(m_) for m_ in nm])
    ha = np.array([m_.GetNumHeavyAtoms() for m_ in nm], float)
    arms = {"LOGP": logp, "HA": ha, "S_A": sa.predict_proba(Xt)[:, 1], "S_ORD": so.predict(Xt)}
    rng = np.random.default_rng(223)
    res = {}
    for k, v in arms.items():
        lo, hi = boot(v, y, rng, a.n_boot)
        res[k] = dict(auc=auc(v, y), lo=float(lo), hi=float(hi), rho_pEC50=float(spearmanr(v, 6 - np.log10(ec))[0]))
        print(f"{k:6s} AUC {res[k]['auc']:.3f} [{lo:.3f}, {hi:.3f}]   Spearman with pEC50 {res[k]['rho_pEC50']:+.2f}")
    keep = np.array([i_ not in SUSPECT for i_ in ids])
    sens = {k: auc(v[keep], y[keep]) for k, v in arms.items()}
    print("sensitivity (36 and 37 dropped): " + ", ".join(f"{k} {v:.3f}" for k, v in sens.items()))
    L = res["LOGP"]
    r1 = "LOGP REPLICATES" if (L["auc"] >= 0.65 and L["lo"] > 0.50) else ("LOGP REVERSES" if L["hi"] < 0.50 else "INCONCLUSIVE")
    best = "S_A" if res["S_A"]["auc"] >= res["S_ORD"]["auc"] else "S_ORD"
    dif = []
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(a.n_boot):
        ix = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        dif.append(auc(arms[best][ix], y[ix]) - auc(logp[ix], y[ix]))
    dm = res[best]["auc"] - L["auc"]
    dlo, dhi = np.percentile(dif, [2.5, 97.5])
    r2 = f"LEARNED ADDS ({best})" if (dm >= 0.10 and dlo > 0) else (f"LEARNED LOSES ({best})" if (dm <= -0.10 and dhi < 0) else "NO DIFFERENCE")
    print(f"READING 1 (declared): {r1}\nREADING 2 (declared): best learned {best} - LOGP {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}] -> {r2}")
    f222 = R / "e222_part1_loso.csv"
    if f222.exists():
        t = pd.read_csv(f222)
        lg = [c_ for c_ in t.columns if c_.upper() == "LOGP"]
        if lg:
            v = np.r_[t[lg[0]].dropna().to_numpy(float), L["auc"]]
            bs = [rng.choice(v, len(v)).mean() for _ in range(a.n_boot)]
            print(f"READING 3: pooled LOGP over {len(v)} series: mean {v.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]; series above 0.5: {int((v > 0.5).sum())} of {len(v)}")
            res["pooled"] = dict(n=len(v), mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), above_half=int((v > 0.5).sum()))
        else:
            print("READING 3: no LOGP column in e222_part1_loso.csv (columns: " + ", ".join(t.columns) + ")")
    else:
        print("READING 3: reports\\e222_part1_loso.csv not found")
    fl = Chem.MolFromSmiles("Cc1cc(OCc2ccc(F)cc2)cc(C)c1NC(=O)Cc1ccccc1")
    print(f"descriptive single compound (Xiang 2026, fluoxakalner, EC50 0.36 uM Kv7.2/7.3; printed logP 2.54): Crippen logP {Crippen.MolLogP(fl):.2f}")
    res.update(reading1=r1, reading2=r2, sensitivity=sens, overlap_with_training=overlap)
    (R / "e223b_result.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote reports\\e223b_result.json")


if __name__ == "__main__":
    main()
