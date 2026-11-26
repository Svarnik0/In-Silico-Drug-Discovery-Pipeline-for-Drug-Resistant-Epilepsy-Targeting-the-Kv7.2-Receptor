#!/usr/bin/env python
"""
E226 (declared in docs/experiment_log.md BEFORE it is run): CAN THE BETTER OF LOGP AND THE LEARNED MODEL BE CHOSEN PER SERIES - (A) FROM LABEL-FREE FEATURES OF THE SERIES (routing), (B) FROM A FEW LABELLED COMPOUNDS (a CRO round-1 readout, selection)? No model is adopted; production untouched; no gate moves.
Background (E222, E223b, E225): over 12 series the learned arm S_ORD (mean AUC 0.719) and LOGP (0.689) are complementary: S_ORD varies less (SD 0.085 vs 0.166), the largest gains of S_ORD sit where LOGP is below 0.5 (ML213, Qian), and the best-of-two per series (an oracle) would give 0.765; proximity to the training chemistry does not explain it (E225). The question is whether the better arm can be identified WITHOUT the labels of the series (A) or with a handful (B).
Data: the 11 evaluation series of E222 (leave-one-series-out S_ORD, S_A recomputed here per compound, same features, models and seeds as E222: HGB depth 3, 200 iterations, learning rate 0.05, min leaf 20, weight 1/sqrt(series size), features centred within series, the held-out series centred on its own mean) plus the Qian 2024 series (E223b: 24 compounds, trained on all 18 training series). Per compound: logP (Crippen), heavy atoms, S_ORD, S_A, label A/I (G not used here). Table saved to reports\\e226_compound_scores.csv. Arms: LOGP, S_ORD, MIX = mean of the within-series percentile ranks of LOGP and S_ORD (fixed equal weights, nothing fitted).
PART 0 (descriptive): mean within-series AUC of LOGP, S_ORD, S_A, MIX over the 12 series with a series bootstrap; the oracle best-of-two.
PART A, label-free routing. Three indicators fixed in advance, computed per series on ALL its compounds without using labels or scores: IND1 = SD of logP; IND2 = Spearman correlation of logP with heavy-atom count; IND3 = share of compounds with logP >= 4. (a) Descriptive: Spearman across the 12 series of each indicator with the LOGP AUC and with GAIN = S_ORD - LOGP, bootstrap over series 5,000. (b) Leave-one-series-out ROUTER: for the held-out series, for every indicator and direction and every midpoint threshold fit on the other 11 series, the rule 'use S_ORD if the indicator is above (or below) the threshold, else LOGP' is scored by the mean AUC it would give on those 11; the best (indicator, direction, threshold) is applied to the held-out series. ROUTED = the mean over the 12 held-out series of the AUC of the chosen arm. READING A: ROUTING WORKS if ROUTED - max(mean LOGP, mean S_ORD) >= +0.02 with a series-bootstrap lower bound (paired) > 0 ; ROUTING HARMS if <= -0.02 with the upper bound < 0; otherwise NO LABEL-FREE ROUTER.
PART B, selection from k labelled compounds. For k in (8, 12, 16): per series, 200 random draws of k labelled compounds with at least 2 of each class (series with fewer than k + 6 compounds or too few of a class are skipped for that k and counted); the arm (LOGP or S_ORD) with the higher AUC on the k drawn is chosen (ties go to MIX); its AUC is measured on the remaining compounds; averaged over draws; then the mean over series. Compared with always-LOGP, always-S_ORD, always-MIX and the oracle on the same remaining compounds. READING B (per k): SELECTION WORKS if SELECTED - max(always LOGP, always S_ORD) >= +0.02 with a series-bootstrap lower bound > 0; WEAK if between 0 and +0.02 or the bound <= 0 while the mean is positive; otherwise NO GAIN. Reported also: share of series where the chosen arm was the better arm on the remaining compounds.
Predictions (mine; the 12 per-series AUCs are known to me, the compound-level results are not): MIX mean 0.70-0.76 and above both single arms (55 %); READING A: NO LABEL-FREE ROUTER 70 %, WORKS 20 %, HARMS 10 %; READING B: NO GAIN or WEAK at k = 8 (80 %), WORKS at k = 16 25 %.
Caveats: 12 series, 5-145 A/I compounds each (Biohaven series dominate the compound count; series are equal-weighted); S_ORD is trained on series that include the other Biohaven patents (siblings help it for the three 2023 Biohaven series); indicators are label-free but not independent of the learning problem; with three indicators and many thresholds the routed result is fitted on 11 series each time (nested) - the LOSO design protects against leakage but not against low power; random draws are seeded (226); selection from k compounds is noisy for series with few actives (Qian has 5).
Usage: python scripts\\e226_routing_and_selection.py      (recomputes the 12 per-compound score sets, a few minutes; needs reports\\all_extractions_combined.csv and e223b_qian2024_series.py in scripts)
"""
from __future__ import annotations
import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from e223b_qian2024_series import HGB, MERGE, ORD, SERIES, centre, rd_desc

RDLogger.DisableLog("rdApp.*")


def auc(s, y):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def rank(x):
    return pd.Series(np.asarray(x, float)).rank(pct=True).to_numpy()


def boot_mean(v, rng, n):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_diff(a_, b_, rng, n):
    a_, b_ = np.asarray(a_, float), np.asarray(b_, float)
    ok = np.isfinite(a_) & np.isfinite(b_)
    a_, b_ = a_[ok], b_[ok]
    dv = a_ - b_
    bs = [rng.choice(dv, len(dv)).mean() for _ in range(n)]
    return float(dv.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_rho(x, y, rng, n):
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = []
    for _ in range(n):
        ix = rng.choice(len(x), len(x))
        if len(np.unique(x[ix])) < 3 or len(np.unique(y[ix])) < 3:
            continue
        out.append(spearmanr(x[ix], y[ix])[0])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def compute_scores():
    R = DIRS["reports"]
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
    for c_ in "AGI":
        if c_ not in cnt.columns:
            cnt[c_] = 0
    elig = [s_ for s_ in cnt.index if cnt.loc[s_, "A"] >= 5 and cnt.loc[s_, "I"] >= 5]
    trn = set(cnt.index[(cnt["A"] >= 1) & (cnt["I"] >= 1)])
    mols = [Chem.MolFromSmiles(s_) for s_ in d["smiles"]]
    logp = np.array([Crippen.MolLogP(m_) for m_ in mols])
    ha = np.array([m_.GetNumHeavyAtoms() for m_ in mols], float)
    RD = rd_desc(mols)
    okc = [c_ for c_ in RD.columns if RD[c_].notna().mean() > 0.99 and RD[c_].std() > 1e-8]
    med = RD[okc].median()
    scl = StandardScaler().fit(RD[okc].fillna(med).to_numpy(float))
    RDs = np.clip(scl.transform(RD[okc].fillna(med).to_numpy(float)), -6, 6)
    lab, ser, key = d["label"].to_numpy(), d["series"].to_numpy(), d["key"].to_numpy()
    ordy = np.array([ORD[x] for x in lab], float)
    w_all = 1.0 / np.sqrt(pd.Series(ser).map(pd.Series(ser).value_counts()).to_numpy())

    def fit(tr):
        X = centre(RDs[tr], ser[tr])
        return (HistGradientBoostingClassifier(**HGB).fit(X, (lab[tr] == "A").astype(int), sample_weight=w_all[tr]),
                HistGradientBoostingRegressor(**HGB).fit(X, centre(ordy[tr][:, None], ser[tr])[:, 0], sample_weight=w_all[tr]))

    rows = []
    for hs in elig:
        te = np.where(ser == hs)[0]
        hold = set(key[te])
        tr = np.array([i for i in np.where(np.isin(ser, list(trn)) & (ser != hs))[0] if key[i] not in hold])
        sa, so = fit(tr)
        Xt = RDs[te] - RDs[te].mean(axis=0)
        pa, po = sa.predict_proba(Xt)[:, 1], so.predict(Xt)
        for j, i in enumerate(te):
            if lab[i] in ("A", "I"):                      # G (grey) compounds are scored by the models but are not part of the A-vs-I evaluation
                rows.append((hs, lab[i], logp[i], ha[i], po[j], pa[j], True))
        print(f"  scored {hs}", flush=True)
    # Qian: trained on all training series
    qk = {MolToInchiKey(standardize(s_[1]))[:14] for s_ in SERIES}
    tr = np.array([i for i in np.where(np.isin(ser, list(trn)))[0] if key[i] not in qk])
    sa, so = fit(tr)
    qm = [standardize(s_[1]) for s_ in SERIES]
    RDq = rd_desc(qm)
    Xq = np.clip(scl.transform(RDq[okc].fillna(med).to_numpy(float)), -6, 6)
    Xq = Xq - Xq.mean(axis=0)
    pa, po = sa.predict_proba(Xq)[:, 1], so.predict(Xq)
    for j, s_ in enumerate(SERIES):
        rows.append(("QIAN2024", "A" if s_[2] <= 10 else "I", Crippen.MolLogP(qm[j]), qm[j].GetNumHeavyAtoms(), po[j], pa[j], True))
    T = pd.DataFrame(rows, columns=["series", "label", "logp", "ha", "s_ord", "s_a", "keep"])
    # label-free indicators use ALL compounds of the series incl. G (evaluation series only; Qian uses its 24)
    ind = {}
    for hs in elig:
        ix = ser == hs
        ind[hs] = (float(np.std(logp[ix])), float(spearmanr(logp[ix], ha[ix])[0]), float((logp[ix] >= 4).mean()))
    qlp = np.array([Crippen.MolLogP(m_) for m_ in qm])
    qha = np.array([m_.GetNumHeavyAtoms() for m_ in qm], float)
    ind["QIAN2024"] = (float(np.std(qlp)), float(spearmanr(qlp, qha)[0]), float((qlp >= 4).mean()))
    T.to_csv(R / "e226_compound_scores.csv", index=False)
    return T, ind


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e226_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e226_result.json exists: E226 already ran (--force-rescore needs a logged reason)")
    T, ind = compute_scores()
    sers = list(dict.fromkeys(T["series"]))
    rng = np.random.default_rng(226)
    y = {s_: (T.loc[T["series"] == s_, "label"] == "A").to_numpy().astype(int) for s_ in sers}
    arm = {s_: dict(LOGP=T.loc[T["series"] == s_, "logp"].to_numpy(), S_ORD=T.loc[T["series"] == s_, "s_ord"].to_numpy(), S_A=T.loc[T["series"] == s_, "s_a"].to_numpy()) for s_ in sers}
    for s_ in sers:
        arm[s_]["MIX"] = (rank(arm[s_]["LOGP"]) + rank(arm[s_]["S_ORD"])) / 2
    per = pd.DataFrame({k: [auc(arm[s_][k], y[s_]) for s_ in sers] for k in ("LOGP", "S_ORD", "S_A", "MIX")}, index=sers)
    per["ORACLE"] = per[["LOGP", "S_ORD"]].max(axis=1)
    print(per.round(3).to_string())
    res = {"per_series": per.to_dict()}
    print("\nPART 0 (12 series, equal weight)")
    for k in per.columns:
        m, lo, hi = boot_mean(per[k].to_numpy(), rng, a.n_boot)
        res[f"mean_{k}"] = [m, lo, hi]
        print(f"  {k:7s} {m:.3f} [{lo:.3f}, {hi:.3f}]")
    # ---------- Part A ----------
    names = ["IND1_sd_logP", "IND2_rho_logP_HA", "IND3_share_logP_ge4"]
    I = pd.DataFrame([ind[s_] for s_ in sers], index=sers, columns=names)
    gain = (per["S_ORD"] - per["LOGP"]).to_numpy()
    print("\nPART A (a): across the series")
    for nm in names:
        r1, r2 = spearmanr(I[nm], per["LOGP"])[0], spearmanr(I[nm], gain)[0]
        l1, h1 = boot_rho(I[nm], per["LOGP"], rng, a.n_boot)
        l2, h2 = boot_rho(I[nm], gain, rng, a.n_boot)
        print(f"  {nm:22s} rho with LOGP AUC {r1:+.2f} [{l1:+.2f}, {h1:+.2f}]; with gain {r2:+.2f} [{l2:+.2f}, {h2:+.2f}]")
        res[f"rho_{nm}"] = dict(logp=[r1, l1, h1], gain=[r2, l2, h2])
    routed = []
    chosen = []
    for h in sers:
        others = [s_ for s_ in sers if s_ != h]
        best = (-1, None)
        for nm in names:
            vals = I.loc[others, nm].to_numpy()
            ths = np.unique(np.round((np.sort(vals)[1:] + np.sort(vals)[:-1]) / 2, 6))
            for th in ths:
                for sign in (1, -1):
                    sc = np.mean([per.loc[s_, "S_ORD"] if sign * (I.loc[s_, nm] - th) > 0 else per.loc[s_, "LOGP"] for s_ in others])
                    if sc > best[0]:
                        best = (sc, (nm, th, sign))
        nm, th, sign = best[1]
        use = "S_ORD" if sign * (I.loc[h, nm] - th) > 0 else "LOGP"
        routed.append(per.loc[h, use])
        chosen.append(f"{h}: {use} ({nm} {'>' if sign > 0 else '<'} {th:.3f})")
    routed = np.array(routed)
    best_single = max(per["LOGP"].mean(), per["S_ORD"].mean())
    bsa = "LOGP" if per["LOGP"].mean() >= per["S_ORD"].mean() else "S_ORD"
    dm, dlo, dhi = boot_diff(routed, per[bsa].to_numpy(), rng, a.n_boot)
    ra = "ROUTING WORKS" if (dm >= 0.02 and dlo > 0) else ("ROUTING HARMS" if (dm <= -0.02 and dhi < 0) else "NO LABEL-FREE ROUTER")
    print("  (b) leave-one-series-out router choices:\n   " + "\n   ".join(chosen))
    print(f"READING A (declared): ROUTED mean {routed.mean():.3f} vs best single arm {bsa} {best_single:.3f}: paired diff {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}] -> {ra}")
    res.update(routed_mean=float(routed.mean()), reading_A=ra, routed_diff=[dm, dlo, dhi], router_choices=chosen)
    # ---------- Part B ----------
    print("\nPART B: selection from k labelled compounds")
    resB = {}
    for k in (8, 12, 16):
        rows = []
        for s_ in sers:
            yy = y[s_]
            n = len(yy)
            if n < k + 6:
                rows.append((s_, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
                continue
            sel_a, l_a, o_a, m_a, orc, hit = [], [], [], [], [], []
            for _ in range(a.draws):
                ix = rng.permutation(n)[:k]
                if min(yy[ix].sum(), k - yy[ix].sum()) < 2:
                    continue
                rest = np.setdiff1d(np.arange(n), ix)
                if min(yy[rest].sum(), len(rest) - yy[rest].sum()) < 3:
                    continue
                al, ao = auc(arm[s_]["LOGP"][ix], yy[ix]), auc(arm[s_]["S_ORD"][ix], yy[ix])
                rl, ro, rm = auc(arm[s_]["LOGP"][rest], yy[rest]), auc(arm[s_]["S_ORD"][rest], yy[rest]), auc(arm[s_]["MIX"][rest], yy[rest])
                pick = "MIX" if al == ao else ("LOGP" if al > ao else "S_ORD")
                got = {"LOGP": rl, "S_ORD": ro, "MIX": rm}[pick]
                sel_a.append(got), l_a.append(rl), o_a.append(ro), m_a.append(rm), orc.append(max(rl, ro))
                hit.append(float(got >= max(rl, ro) - 1e-12))
            if len(sel_a) < 20:
                rows.append((s_, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
            else:
                rows.append((s_, np.mean(sel_a), np.mean(l_a), np.mean(o_a), np.mean(m_a), np.mean(orc), np.mean(hit)))
        B = pd.DataFrame(rows, columns=["series", "SELECTED", "LOGP", "S_ORD", "MIX", "ORACLE", "pick_best"]).set_index("series")
        used = B["SELECTED"].notna().sum()
        sb = "LOGP" if B["LOGP"].mean() >= B["S_ORD"].mean() else "S_ORD"
        dm, dlo, dhi = boot_diff(B["SELECTED"].to_numpy(), B[sb].to_numpy(), rng, a.n_boot)
        rb = "SELECTION WORKS" if (dm >= 0.02 and dlo > 0) else ("WEAK" if dm > 0 else "NO GAIN")
        print(f"  k={k:2d}: series used {used}/{len(sers)}; mean SELECTED {B['SELECTED'].mean():.3f}, LOGP {B['LOGP'].mean():.3f}, S_ORD {B['S_ORD'].mean():.3f}, MIX {B['MIX'].mean():.3f}, ORACLE {B['ORACLE'].mean():.3f}; chose the better arm in {B['pick_best'].mean():.2f} of draws")
        print(f"        READING B (declared): SELECTED - always-{sb} {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}] -> {rb}")
        resB[k] = dict(used=int(used), selected=float(B["SELECTED"].mean()), diff=[dm, dlo, dhi], reading=rb, mix=float(B["MIX"].mean()), oracle=float(B["ORACLE"].mean()))
    res["partB"] = resB
    (R / "e226_result.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote reports\\e226_compound_scores.csv, e226_result.json")


if __name__ == "__main__":
    main()
