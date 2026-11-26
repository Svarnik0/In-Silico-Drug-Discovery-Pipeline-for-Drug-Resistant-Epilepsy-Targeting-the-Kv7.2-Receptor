#!/usr/bin/env python
"""
E222 (declared in docs/experiment_log.md BEFORE it is run): (1) DO GROUP-SPECIALISED MODELS, COMBINED, SEPARATE ACTIVES FROM INACTIVES INSIDE A SERIES BETTER THAN ONE ORDINAL MODEL OR LOGP, and (2) CAN POTENCY RANK COMPOUNDS INSIDE A CHEMOTYPE (and does it need series-specific data). Production models untouched; no gate moves; nothing adopted. Needs reports\\all_extractions_combined.csv, scripts\\e214_series_trained_biohaven.py (auc2, butina_sim), scripts\\gc_v2_decoys.py (props), chem_utils, common.
PART 1, SPECIALISTS. Data and cleaning exactly as E216/E217 (labels A/G/I, KNOPP_US9481653 excluded, series merges, flat-structure dedup, conflicting flat structures dropped; evaluation series = >= 5 A and >= 5 I; training uses all series with >= 1 A and >= 1 I). Features: the RDKit descriptors of E216 (standardised, clipped to +/-6) centred within each series; the held-out series is centred on its own mean. Specialists (HistGradientBoosting, depth 3, 200 iterations, learning rate 0.05, min leaf 20, sample weight 1/sqrt(series size), random_state 222): S_A = classifier A versus not-A; S_I = classifier I versus not-I (score used = minus its probability); S_G = classifier G versus not-G (trained only where G exists, i.e. the Biohaven series; score used = its probability, since G sits between A and I, it is entered as a free feature of the stack and not assumed monotone); S_ORD = regressor on the ordinal I=0, G=1, A=2 (the E216 HGB_C arm). Combinations: RANKAVG = mean of the within-series ranks of S_A, -S_I and S_ORD; STACK = logistic regression (C = 1) on the within-series ranks of S_A, -S_I, S_G, S_ORD and the within-series rank of Crippen logP, fitted on the OUT-OF-SERIES predictions of the training series (nested: each training series is predicted by specialists trained on the other training series), target A (1) versus I (0) among A/I compounds, then applied to the held-out series. Baselines: LOGP (Crippen logP, higher = active), S_ORD alone (= HGB_C), PROP8_C ridge (as E216). Metric: within-series AUC A vs I, leave-one-series-out over the evaluation series, equal-weight mean, series bootstrap 5,000, also the paired difference to the best of LOGP and S_ORD (bootstrap over series).
READING 1 (declared): ENSEMBLE ADDS if the best of STACK and RANKAVG exceeds max(LOGP, S_ORD) by >= 0.03 on the mean AND the lower bound of the paired bootstrap difference is > 0; WEAK GAIN if the difference is 0.01-0.03 or the lower bound is <= 0; otherwise NO GAIN. Two combinations enter, so a lead is reported with that count.
PART 2, POTENCY RANKING INSIDE A CHEMOTYPE. Series with numeric potency (fixed list, declared): US20250002452A1, WO2024121046, WO2024121048, WO2025252599, WO2025252600 (patents without A/I labels in the extraction file; the first number before 'uM' or 'nM' in value_printed, EC50, all converted to uM; censored values such as '>' or '<' and category entries are excluded), BOCK2019_CMC14_952, AMATO2011 (T1-T3 merged), QI2011_EJMC46_934, ICAGEN_ROCHE_US20240316020 (the value after 'best' or the first value). pEC50 = 6 - log10(EC50 in uM). Evaluation series = >= 20 numeric potencies and a pEC50 range >= 1.0 log unit. Arms, Spearman rho between predicted and measured pEC50 inside the series (equal-weight mean over series, bootstrap over series): LOGP (higher logP = more potent), HA (more heavy atoms = more potent), LOSO_PROP8 (ridge alpha 1 on the 8 project properties, centred within series, trained on the OTHER potency series), LOSO_HGB (HGB regressor on centred RDKit descriptors, trained on the other potency series), INSERIES_HGB (the same regressor trained on the series itself in 5-fold cluster-grouped cross-validation, Butina similarity 0.65 clusters, predictions pooled in the series). Compounds of the held-out series are removed from every training set (flat key).
READING 2 (declared): POTENCY TRANSFERS ACROSS SERIES if the better of LOSO_PROP8 and LOSO_HGB has mean rho >= 0.30 with bootstrap lower bound > 0 AND exceeds the better of LOGP and HA by >= 0.05; otherwise NOT SHOWN. WITHIN-SERIES POTENCY LEARNING if INSERIES_HGB mean rho >= 0.35 and exceeds the better LOSO arm by >= 0.10; otherwise NOT SHOWN. Also reported, descriptive: whether the ordering by potency within the A compounds of the labelled series (not used here) is the same sign for logP.
Predictions (mine, blind): Part 1: NO GAIN (70 %), WEAK GAIN (20 %), ENSEMBLE ADDS (10 %); S_G adds no weight in the stack (the logistic coefficient of S_G has |z| < 1 in most folds). Part 2: LOGP mean rho 0.15-0.35; POTENCY TRANSFERS ACROSS SERIES NOT SHOWN (70 %); INSERIES_HGB mean rho 0.30-0.50, WITHIN-SERIES LEARNING (35 %).
Caveats: EC50 values of different patents come from different assays; within-series ranks avoid mixing, but a patent table mixes assay formats only rarely; the five patent series are 25-99 compounds each (rho noise about +/-0.2 per series); A/I labels compare actives with authors' chosen inactives; the stack's training uses only 10 inner series; production W/C scores are not used as features (E215 Part B: they add nothing inside a series; scoring the labelled series with models that were trained on them would also be leaky).
Refuses to run twice (reports\\e222_result.json) without --force-rescore.
Usage: python scripts\\e222_specialists_and_potency.py     (about 15-30 minutes)
"""
from __future__ import annotations
import argparse
import json
import re
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from e214_series_trained_biohaven import auc2, butina_sim

RDLogger.DisableLog("rdApp.*")
ORD = {"I": 0, "G": 1, "A": 2}
MERGE = {"AMATO2011_T1": "AMATO2011", "AMATO2011_T2": "AMATO2011", "AMATO2011_T3": "AMATO2011", "ML213_2011_T1": "ML213_2011", "ML213_2011_T2": "ML213_2011", "BIOHAVEN_WO2023164538": "BIOHAVEN_WO2023164536"}
POT_SERIES = ["US20250002452A1", "WO2024121046", "WO2024121048", "WO2025252599", "WO2025252600", "BOCK2019_CMC14_952", "AMATO2011", "QI2011_EJMC46_934", "ICAGEN_ROCHE_US20240316020"]
HGB = dict(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=222)


def centre(X, grp):
    X = np.asarray(X, float).copy()
    for g_ in np.unique(grp):
        ix = grp == g_
        X[ix] = X[ix] - X[ix].mean(axis=0)
    return X


def rank_in(x, grp):
    out = np.zeros(len(x))
    for g_ in np.unique(grp):
        ix = np.where(grp == g_)[0]
        out[ix] = pd.Series(np.asarray(x)[ix]).rank(pct=True).to_numpy()
    return out


def boot_mean(v, rng, n):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def parse_ec50(s):
    s = str(s)
    if re.search(r"[<>]|inactive|NC|category", s, re.I):
        return None
    m = re.search(r"best\s+(\d+\.?\d*)", s)
    m2 = re.search(r"(\d+\.?\d*)\s*(nM|uM|µM)", s)
    if m2:
        v = float(m2.group(1))
        return v / 1000.0 if m2.group(2) == "nM" else v
    if m:
        return float(m.group(1))
    return None


def rd_desc(mols):
    df = pd.DataFrame([Descriptors.CalcMolDescriptors(m_) for m_ in mols]).replace([np.inf, -np.inf], np.nan)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e222_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e222_result.json exists: E222 already ran (--force-rescore needs a logged reason)")
    raw0 = pd.read_csv(R / "all_extractions_combined.csv", dtype=str, keep_default_na=False)
    raw0["series"] = raw0["source"].map(lambda s_: MERGE.get(s_, s_))
    rng = np.random.default_rng(222)
    out = {}

    # ---------------- Part 1 data ----------------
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
    for c_ in "AGI":
        if c_ not in cnt.columns:
            cnt[c_] = 0
    elig = [s_ for s_ in cnt.index if cnt.loc[s_, "A"] >= 5 and cnt.loc[s_, "I"] >= 5]
    trn = set(cnt.index[(cnt["A"] >= 1) & (cnt["I"] >= 1)])
    lab, ser, key = d["label"].to_numpy(), d["series"].to_numpy(), d["key"].to_numpy()
    mols = [Chem.MolFromSmiles(s_) for s_ in d["smiles"]]
    logp = np.array([Crippen.MolLogP(m_) for m_ in mols])
    P8 = np.asarray(props(list(d["smiles"])), float)
    RD = rd_desc(mols)
    okc = [c_ for c_ in RD.columns if RD[c_].notna().mean() > 0.99 and RD[c_].std() > 1e-8]
    RDs = np.clip(StandardScaler().fit_transform(RD[okc].fillna(RD[okc].median()).to_numpy(float)), -6, 6)
    ordy = np.array([ORD[x] for x in lab], float)
    w_all = 1.0 / np.sqrt(pd.Series(ser).map(pd.Series(ser).value_counts()).to_numpy())
    print(f"Part 1: labelled compounds {len(d)}; evaluation series {len(elig)}; training series {len(trn)}; descriptors {RDs.shape[1]}", flush=True)

    def fit_specialists(tr):
        X = centre(RDs[tr], ser[tr])
        w = w_all[tr]
        L = lab[tr]
        sp = {}
        sp["A"] = HistGradientBoostingClassifier(**HGB).fit(X, (L == "A").astype(int), sample_weight=w)
        sp["I"] = HistGradientBoostingClassifier(**HGB).fit(X, (L == "I").astype(int), sample_weight=w)
        if (L == "G").sum() >= 20:
            sp["G"] = HistGradientBoostingClassifier(**HGB).fit(X, (L == "G").astype(int), sample_weight=w)
        sp["ORD"] = HistGradientBoostingRegressor(**HGB).fit(X, centre(ordy[tr][:, None], ser[tr])[:, 0], sample_weight=w)
        return sp

    def predict_specialists(sp, te):
        Xt = RDs[te] - RDs[te].mean(axis=0)
        res = dict(A=sp["A"].predict_proba(Xt)[:, 1], I=-sp["I"].predict_proba(Xt)[:, 1], ORD=sp["ORD"].predict(Xt))
        res["G"] = sp["G"].predict_proba(Xt)[:, 1] if "G" in sp else np.full(len(te), 0.5)
        return res

    def features_for_stack(pred, lp_rank_src):
        return np.c_[pred["A"], pred["I"], pred["G"], pred["ORD"], lp_rank_src]

    tab = {}
    coefs = []
    for hs in elig:
        te = np.where(ser == hs)[0]
        hold = set(key[te])
        tr_all = np.array([i for i in np.where(np.isin(ser, list(trn)) & (ser != hs))[0] if key[i] not in hold])
        sp = fit_specialists(tr_all)
        pr = predict_specialists(sp, te)
        rk = {k_: pd.Series(v_).rank(pct=True).to_numpy() for k_, v_ in pr.items()}
        lp_rk = pd.Series(logp[te]).rank(pct=True).to_numpy()
        row = {}
        row["LOGP"] = auc2(logp[te], lab[te], ["A"], ["I"])
        row["S_A"] = auc2(pr["A"], lab[te], ["A"], ["I"])
        row["S_I"] = auc2(pr["I"], lab[te], ["A"], ["I"])
        row["S_ORD"] = auc2(pr["ORD"], lab[te], ["A"], ["I"])
        ra = (rk["A"] + rk["I"] + rk["ORD"]) / 3.0
        row["RANKAVG"] = auc2(ra, lab[te], ["A"], ["I"])
        yc = centre(P8[tr_all], ser[tr_all])
        m1 = Ridge(alpha=1.0).fit(yc, centre(ordy[tr_all][:, None], ser[tr_all])[:, 0], sample_weight=w_all[tr_all])
        row["PROP8_C"] = auc2(m1.predict(P8[te] - P8[te].mean(axis=0)), lab[te], ["A"], ["I"])
        # nested stack: out-of-series predictions of the training series
        tser = [s_ for s_ in trn if s_ != hs]
        Z, Y = [], []
        for ts_ in tser:
            ti = np.where(ser == ts_)[0]
            ti = np.array([i for i in ti if key[i] not in hold])
            if len(ti) < 5:
                continue
            tr_in = np.array([i for i in tr_all if ser[i] != ts_ and key[i] not in set(key[ti])])
            if len(tr_in) < 50:
                continue
            spi = fit_specialists(tr_in)
            pri = predict_specialists(spi, ti)
            rki = np.c_[[pd.Series(pri[k_]).rank(pct=True).to_numpy() for k_ in ("A", "I", "G", "ORD")]].T
            Zi = np.c_[rki, pd.Series(logp[ti]).rank(pct=True).to_numpy()]
            sel = np.isin(lab[ti], ["A", "I"])
            if sel.sum() >= 4 and len(set(lab[ti][sel])) == 2:
                Z.append(Zi[sel])
                Y.append((lab[ti][sel] == "A").astype(int))
        if Z:
            Zc, Yc = np.vstack(Z), np.concatenate(Y)
            meta = LogisticRegression(C=1.0, max_iter=1000).fit(Zc, Yc)
            coefs.append(meta.coef_[0].tolist())
            zt = np.c_[rk["A"], rk["I"], rk["G"], rk["ORD"], lp_rk]
            row["STACK"] = auc2(meta.decision_function(zt), lab[te], ["A"], ["I"])
        else:
            row["STACK"] = np.nan
        tab[hs] = row
        print(f"  {hs:26s} " + "  ".join(f"{k_} {v_:.3f}" for k_, v_ in row.items()), flush=True)
    T = pd.DataFrame(tab).T
    res1 = {}
    for ar in T.columns:
        m_, l_, h_ = boot_mean(T[ar].to_numpy(float), rng, a.n_boot)
        res1[ar] = dict(mean=m_, lo=l_, hi=h_)
        print(f"{ar:8s} mean {m_:.3f} [{l_:.3f}, {h_:.3f}]")
    best_base = np.maximum(T["LOGP"].to_numpy(float), T["S_ORD"].to_numpy(float))
    best_comb = max(("STACK", "RANKAVG"), key=lambda k_: res1[k_]["mean"] if np.isfinite(res1[k_]["mean"]) else -1)
    diff = T[best_comb].to_numpy(float) - best_base
    dm, dl, dh = boot_mean(diff, rng, a.n_boot)
    rd1 = "ENSEMBLE ADDS" if (dm >= 0.03 and dl > 0) else ("WEAK GAIN" if dm >= 0.01 else "NO GAIN")
    print(f"READING 1 (as declared): best combination {best_comb}; difference to max(LOGP, S_ORD) per series: mean {dm:+.3f} [{dl:+.3f}, {dh:+.3f}] -> {rd1}")
    if coefs:
        cm = np.mean(coefs, axis=0)
        print("  mean stack coefficients on ranks (S_A, -S_I, S_G, S_ORD, logP): " + ", ".join(f"{x:+.2f}" for x in cm))
        out["stack_coef_mean"] = [float(x) for x in cm]
    out["part1"] = dict(table=T.to_dict(orient="index"), summary=res1, best_combination=best_comb, diff=dict(mean=dm, lo=dl, hi=dh), reading=rd1)
    T.to_csv(R / "e222_part1_loso.csv")

    # ---------------- Part 2 ----------------
    print("\nPart 2: potency inside chemotypes", flush=True)
    pr_rows = []
    for ser_name, g in raw0.groupby("series"):
        if ser_name not in POT_SERIES:
            continue
        for s_, v_ in zip(g["smiles"], g["value_printed"]):
            ec = parse_ec50(v_)
            m_ = standardize(s_)
            if ec is None or ec <= 0 or m_ is None:
                continue
            pr_rows.append((ser_name, Chem.MolToSmiles(m_), MolToInchiKey(m_)[:14], 6 - np.log10(ec)))
    pdx = pd.DataFrame(pr_rows, columns=["series", "smiles", "key", "pEC50"]).drop_duplicates(["series", "key"]).reset_index(drop=True)
    pe = pdx.groupby("series")["pEC50"].agg(["count", lambda x: x.max() - x.min()])
    pe.columns = ["n", "range"]
    ev2 = [s_ for s_ in pe.index if pe.loc[s_, "n"] >= 20 and pe.loc[s_, "range"] >= 1.0]
    print(pe.round(2).to_string())
    print(f"  potency evaluation series ({len(ev2)}): {ev2}")
    out["part2_series"] = {s_: dict(n=int(pe.loc[s_, "n"]), range=float(pe.loc[s_, "range"])) for s_ in pe.index}
    if len(ev2) < 3:
        print("  fewer than 3 potency series: Part 2 descriptive only (no reading)")
    pser, pkey, py = pdx["series"].to_numpy(), pdx["key"].to_numpy(), pdx["pEC50"].to_numpy()
    pm = [Chem.MolFromSmiles(s_) for s_ in pdx["smiles"]]
    plogp = np.array([Crippen.MolLogP(m_) for m_ in pm])
    pha = np.array([m_.GetNumHeavyAtoms() for m_ in pm], float)
    pP8 = np.asarray(props(list(pdx["smiles"])), float)
    pRD = rd_desc(pm).reindex(columns=okc)
    pRDs = np.clip(StandardScaler().fit(RD[okc].fillna(RD[okc].median()).to_numpy(float)).transform(pRD.fillna(RD[okc].median()).to_numpy(float)), -6, 6)
    pw = 1.0 / np.sqrt(pd.Series(pser).map(pd.Series(pser).value_counts()).to_numpy())
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pfp = [gen.GetFingerprint(m_) for m_ in pm]
    ptab = {}
    for hs in ev2:
        te = np.where(pser == hs)[0]
        hold = set(pkey[te])
        tr = np.array([i for i in np.where((pser != hs) & np.isin(pser, ev2))[0] if pkey[i] not in hold])
        row = {"LOGP": spearmanr(plogp[te], py[te])[0], "HA": spearmanr(pha[te], py[te])[0]}
        yc = centre(py[tr][:, None], pser[tr])[:, 0]
        if len(tr) >= 30:
            m1 = Ridge(alpha=1.0).fit(centre(pP8[tr], pser[tr]), yc, sample_weight=pw[tr])
            row["LOSO_PROP8"] = spearmanr(m1.predict(pP8[te] - pP8[te].mean(axis=0)), py[te])[0]
            m2 = HistGradientBoostingRegressor(**HGB).fit(centre(pRDs[tr], pser[tr]), yc, sample_weight=pw[tr])
            row["LOSO_HGB"] = spearmanr(m2.predict(pRDs[te] - pRDs[te].mean(axis=0)), py[te])[0]
        # in-series, cluster-grouped 5-fold CV
        cl = butina_sim([pfp[i] for i in te], 0.65)
        fold = np.array([hash(int(c_)) % 5 for c_ in cl])
        pred = np.full(len(te), np.nan)
        for f_ in range(5):
            trn_i, tst_i = np.where(fold != f_)[0], np.where(fold == f_)[0]
            if len(tst_i) == 0 or len(trn_i) < 10:
                continue
            Xtr = pRDs[te][trn_i] - pRDs[te][trn_i].mean(axis=0)
            mdl = HistGradientBoostingRegressor(**{**HGB, "min_samples_leaf": 5}).fit(Xtr, py[te][trn_i] - py[te][trn_i].mean())
            pred[tst_i] = mdl.predict(pRDs[te][tst_i] - pRDs[te][trn_i].mean(axis=0))
        ok = np.isfinite(pred)
        row["INSERIES_HGB"] = spearmanr(pred[ok], py[te][ok])[0] if ok.sum() >= 10 else np.nan
        ptab[hs] = row
        print(f"  {hs:30s} " + "  ".join(f"{k_} {v_:+.3f}" for k_, v_ in row.items()), flush=True)
    PT = pd.DataFrame(ptab).T
    res2 = {}
    for ar in PT.columns:
        m_, l_, h_ = boot_mean(PT[ar].to_numpy(float), rng, a.n_boot)
        res2[ar] = dict(mean=m_, lo=l_, hi=h_)
        print(f"{ar:13s} mean rho {m_:+.3f} [{l_:+.3f}, {h_:+.3f}]")
    base2 = max(res2["LOGP"]["mean"], res2["HA"]["mean"])
    lo_arms = [k_ for k_ in ("LOSO_PROP8", "LOSO_HGB") if k_ in res2]
    if len(ev2) >= 3 and lo_arms:
        bl = max(lo_arms, key=lambda k_: res2[k_]["mean"])
        t1 = res2[bl]["mean"] >= 0.30 and res2[bl]["lo"] > 0 and res2[bl]["mean"] - base2 >= 0.05
        rd2a = f"POTENCY TRANSFERS ACROSS SERIES ({bl})" if t1 else "NOT SHOWN (across series)"
        ins = res2.get("INSERIES_HGB", dict(mean=np.nan))
        t2 = np.isfinite(ins["mean"]) and ins["mean"] >= 0.35 and ins["mean"] - res2[bl]["mean"] >= 0.10
        rd2b = "WITHIN-SERIES POTENCY LEARNING" if t2 else "NOT SHOWN (within series)"
        print(f"READING 2 (as declared): {rd2a}; {rd2b}  (best of LOGP/HA {base2:+.3f}, best LOSO arm {bl} {res2[bl]['mean']:+.3f})")
    else:
        rd2a = rd2b = "no reading (fewer than 3 potency series)"
    out["part2"] = dict(table=PT.to_dict(orient="index"), summary=res2, reading=[rd2a, rd2b])
    PT.to_csv(R / "e222_part2_potency.csv")
    (R / "e222_result.json").write_text(json.dumps(out, indent=1, default=str))
    print("wrote reports\\e222_part1_loso.csv, e222_part2_potency.csv, e222_result.json")


if __name__ == "__main__":
    main()
