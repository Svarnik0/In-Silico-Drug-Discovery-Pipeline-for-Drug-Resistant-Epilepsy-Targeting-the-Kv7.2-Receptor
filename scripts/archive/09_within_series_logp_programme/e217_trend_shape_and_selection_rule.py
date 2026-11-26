#!/usr/bin/env python
"""
E217 (declared in docs/experiment_log.md BEFORE it is run): SHAPE OF THE LIPOPHILICITY TREND, ITS CONFLICT WITH THE SAFETY FLAGS, AND A FIXED, FULLY COMPUTATIONAL SELECTION RULE FOR THE CRO TEST. Production models untouched; no gate moves; nothing adopted as a model. Needs reports\\all_extractions_combined.csv, reports\\phase3_table_newC2.csv, scripts\\e214_series_trained_biohaven.py (helpers).
Data and series cleaning: identical to E216 (same merges, KNOPP_US9481653 excluded, flat-structure dedup, conflicting flat structures dropped; EVALUATION SERIES = >= 5 A and >= 5 I). Lipophilicity = Crippen logP. Metric = AUC A vs I inside a series, equal-weight mean over series, bootstrap over series (5,000).
PART A, SHAPE. A1: absolute logP bands (<2, 2-3, 3-4, 4-5, >=5): pooled counts of A and I, and the LIFT = mean over series with >= 4 A+I compounds in the band of (A share inside the band minus the series' own A share). A2: window AUC = the within-series AUC computed only on compounds inside a logP window (<3, 3-4, 4-5, >=5), series with >= 3 A and >= 3 I in the window only; mean and number of series. A3: nested leave-one-series-out choice of a shape: score = logP (LINEAR); score = min(logP, cap) with cap chosen from {3, 3.5, 4, 4.5, 5} by the mean AUC on the OTHER evaluation series (CAP); score = -(logP - m)^2 with m chosen from {2.5, 3, 3.5, 4, 4.5, 5} the same way (PEAK). Readings (declared): SATURATES if the A2 mean for window >= 4 (all compounds with logP >= 4) is < 0.55 with >= 4 series qualifying, else NOT SATURATED IN THE DATA RANGE; SHAPE: CAP if nested CAP mean >= LINEAR + 0.02, PEAK if nested PEAK mean >= LINEAR + 0.02 (and PEAK > CAP), otherwise LINEAR IS ENOUGH.
PART B, SAFETY CONFLICT (vendor table). The top 500 compounds by rank_best of reports\\phase3_table_newC2.csv; Crippen logP computed from the smiles; every column whose name contains herg, bbb, pgp, efflux, flag or tier is listed (printed, no judgement on the names) and, for each, the Spearman correlation with logP and, for 0/1 or boolean columns, the flag rate in logP terciles. Reading (declared): CONFLICT if, for the column(s) with 'herg' in the name, the flag rate in the top logP tercile exceeds the rate in the bottom tercile by >= 0.10 (absolute) OR the Spearman correlation with logP is >= 0.20; otherwise NO CLEAR CONFLICT; if no hERG column exists the reading is NOT AVAILABLE (and says so).
PART C, SELECTION RULE (fixed here, applied once, no tuning). Universe = top 200 by rank_best. Stage 1 (chemotype diversity): Butina clusters at Tanimoto (Morgan r2, 2048) >= 0.40; clusters ordered by their best rank_best; ELIGIBLE members = those with n_flags == 0 when a column n_flags exists (else all); clusters without an eligible member are skipped. Stage 2 (inside the cluster): among eligible members with logP <= UB, pick the highest logP; UB = the 90th percentile of logP among the labelled A compounds of the evaluation series (computed and printed; the trend is not claimed beyond the labelled range); if no eligible member has logP <= UB, pick the eligible member with the best rank_best (reason recorded). K = the first 40 clusters with a pick. Baseline pick = the eligible member with the best rank_best. Written: reports\\e217_cro_selection.csv (cluster, size, pick, baseline pick, whether the pick differs, logP, rank_best, n_flags, reason). Reported: number of clusters, share of picks that differ from the baseline, logP distribution of picks and baseline (median, 90th percentile), flag counts, and the number of clusters of size >= 2 where stage 2 acted.
PART D, RETROSPECTIVE CHECK OF STAGE 2 (within chemotype clusters of the labelled series): inside every evaluation series the compounds are clustered (Butina, similarity >= 0.40); for clusters with >= 1 A and >= 1 I the within-cluster concordance P(logP of an A > logP of an I) (ties 0.5) is pooled per series (weights nA x nI), then averaged with equal weight over series (series with such clusters only) with a series bootstrap; also with logP capped at UB (ties then 0.5). Reading (declared): STAGE 2 SUPPORTED WITHIN CLUSTERS if mean >= 0.60 and bootstrap lower bound > 0.50; WEAK if mean 0.55-0.60 or lower bound <= 0.50; NOT SUPPORTED if mean < 0.55.
Predictions (mine, blind): A: lift positive in the 3-4 and 4-5 bands and ~0 or negative at >= 5 (60 %); SATURATES at >= 4 (35 %); SHAPE: LINEAR IS ENOUGH (60 %), CAP (25 %), PEAK (15 %). B: CONFLICT (65 %; hERG models are lipophilicity-driven). C: 25-40 of the 40 picks differ from the baseline; median logP of picks about 0.5-1.0 above the baseline; stage 2 acts in at most 10 clusters of size >= 2 (the shortlist is mostly singletons). D: mean concordance 0.58-0.68, SUPPORTED ~40 %, WEAK ~45 %, NOT SUPPORTED ~15 %.
Caveats: A/I labels come from different rules and the authors' inactives are often polar pharmacophore breaks, so the trend may be partly trivial; the window UB is data-derived (labelled actives) and says nothing about safety; the hERG/n_flags columns are model outputs of unvalidated or partly validated models (E27-E29); Part C is a procedure, not a validated ranking: its only evidence is Part D within labelled series, and the prospective CRO result remains the proof.
Refuses to run twice (reports\\e217_result.json) without --force-rescore.
Usage: python scripts\\e217_trend_shape_and_selection_rule.py
"""
from __future__ import annotations
import argparse
import json
import re
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr

from chem_utils import standardize
from common import DIRS, ensure_directories
from e214_series_trained_biohaven import auc2, butina_sim

RDLogger.DisableLog("rdApp.*")
ORD = {"I": 0, "G": 1, "A": 2}
MERGE = {"AMATO2011_T1": "AMATO2011", "AMATO2011_T2": "AMATO2011", "AMATO2011_T3": "AMATO2011", "ML213_2011_T1": "ML213_2011", "ML213_2011_T2": "ML213_2011", "BIOHAVEN_WO2023164538": "BIOHAVEN_WO2023164536"}
CAPS = [3.0, 3.5, 4.0, 4.5, 5.0]
PEAKS = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
BANDS = [(-99, 2, "<2"), (2, 3, "2-3"), (3, 4, "3-4"), (4, 5, "4-5"), (5, 99, ">=5")]
WINDOWS = [(-99, 3, "<3"), (3, 4, "3-4"), (4, 5, "4-5"), (4, 99, ">=4"), (5, 99, ">=5")]
TOP_UNIVERSE = 200
K_CLUSTERS = 40


def boot_mean(v, rng, n):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def conc(x, lab, cl):
    """within-cluster concordance P(x_A > x_I), ties 0.5, weights nA*nI; returns (value, weight)"""
    num = den = 0.0
    for c_ in np.unique(cl):
        ix = cl == c_
        a_ = x[ix & (lab == "A")]
        i_ = x[ix & (lab == "I")]
        if len(a_) and len(i_):
            d_ = a_[:, None] - i_[None, :]
            num += float(((d_ > 0).sum() + 0.5 * (d_ == 0).sum()))
            den += len(a_) * len(i_)
    return (num / den if den else float("nan")), den


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e217_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e217_result.json exists: E217 already ran (--force-rescore needs a logged reason)")
    fn = R / "all_extractions_combined.csv"
    if not fn.exists():
        raise SystemExit("reports\\all_extractions_combined.csv not found")
    raw = pd.read_csv(fn, dtype=str, keep_default_na=False)
    raw = raw[raw["label"].isin(ORD) & (raw["source"] != "KNOPP_US9481653")]
    raw["series"] = raw["source"].map(lambda s_: MERGE.get(s_, s_))
    recs = []
    for sr, lb, s_ in zip(raw["series"], raw["label"], raw["smiles"]):
        m_ = standardize(s_)
        if m_ is not None:
            recs.append((sr, lb, Chem.MolToSmiles(m_), MolToInchiKey(m_)[:14]))
    d = pd.DataFrame(recs, columns=["series", "label", "smiles", "key"])
    size = d.groupby("series").size()
    owner = d.assign(sz=d["series"].map(size)).sort_values("sz", ascending=False).drop_duplicates("key").set_index("key")["series"]
    d = d[d["series"] == d["key"].map(owner)]
    lab_sets = d.groupby(["series", "key"])["label"].agg(lambda x: set(x))
    conf = {(s_, k_) for (s_, k_), v_ in lab_sets.items() if len(v_) > 1}
    d = d[[(s_, k_) not in conf for s_, k_ in zip(d["series"], d["key"])]].drop_duplicates(["series", "key"]).reset_index(drop=True)
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    for c_ in "AGI":
        if c_ not in cnt.columns:
            cnt[c_] = 0
    elig = [s_ for s_ in cnt.index if cnt.loc[s_, "A"] >= 5 and cnt.loc[s_, "I"] >= 5]
    print(f"labelled compounds {len(d)}; evaluation series ({len(elig)}): " + ", ".join(elig), flush=True)
    lab = d["label"].to_numpy()
    ser = d["series"].to_numpy()
    mols = [Chem.MolFromSmiles(s_) for s_ in d["smiles"]]
    logp = np.array([Crippen.MolLogP(m_) for m_ in mols])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m_) for m_ in mols]
    rng = np.random.default_rng(217)
    out = dict(eligible=elig)
    ev = np.isin(ser, elig)

    # ---------------- Part A ----------------
    print("\nPART A1: absolute logP bands (evaluation series): pooled A / I counts and the lift of the A share")
    a1 = {}
    for lo, hi, nm in BANDS:
        inb = ev & (logp >= lo) & (logp < hi)
        na, ni = int((inb & (lab == "A")).sum()), int((inb & (lab == "I")).sum())
        lifts = []
        for s_ in elig:
            ix = (ser == s_) & (lab != "G")
            ib = ix & (logp >= lo) & (logp < hi)
            if ib.sum() >= 4:
                lifts.append(float((lab[ib] == "A").mean() - (lab[ix] == "A").mean()))
        m_, l_, h_ = boot_mean(lifts, rng, a.n_boot)
        a1[nm] = dict(nA=na, nI=ni, lift=m_, lo=l_, hi=h_, n_series=len(lifts))
        print(f"  logP {nm:5s}: A {na:4d}  I {ni:4d}  lift {m_:+.3f} [{l_:+.3f}, {h_:+.3f}] over {len(lifts)} series")
    out["A1"] = a1
    print("\nPART A2: within-series AUC inside logP windows (series with >= 3 A and >= 3 I in the window)")
    a2 = {}
    for lo, hi, nm in WINDOWS:
        v = []
        for s_ in elig:
            ix = (ser == s_) & (logp >= lo) & (logp < hi)
            if (lab[ix] == "A").sum() >= 3 and (lab[ix] == "I").sum() >= 3:
                v.append(auc2(logp[ix], lab[ix], ["A"], ["I"]))
        m_, l_, h_ = boot_mean(v, rng, a.n_boot)
        a2[nm] = dict(mean=m_, lo=l_, hi=h_, n_series=len(v))
        print(f"  window {nm:5s}: mean AUC {m_:.3f} [{l_:.3f}, {h_:.3f}] over {len(v)} series")
    out["A2"] = a2
    sat_n = a2[">=4"]["n_series"]
    sat = "SATURATES" if (sat_n >= 4 and a2[">=4"]["mean"] < 0.55) else "NOT SATURATED IN THE DATA RANGE"
    if sat_n < 4:
        sat += f" (only {sat_n} series qualify for the >= 4 window; weak evidence)"
    print("READING A2 (as declared): " + sat)

    def shape_auc(s_idx, kind, par):
        x = logp[s_idx]
        sc = x if kind == "LIN" else (np.minimum(x, par) if kind == "CAP" else -(x - par) ** 2)
        return auc2(sc, lab[s_idx], ["A"], ["I"])

    tabs = {}
    for kind, pars in (("LIN", [0]), ("CAP", CAPS), ("PEAK", PEAKS)):
        for p_ in pars:
            tabs[(kind, p_)] = {s_: shape_auc(np.where(ser == s_)[0], kind, p_) for s_ in elig}
    print("\nPART A3: nested leave-one-series-out shape choice")
    res = {}
    for kind, pars in (("LIN", [0]), ("CAP", CAPS), ("PEAK", PEAKS)):
        v, chosen = [], {}
        for hs in elig:
            others = [s_ for s_ in elig if s_ != hs]
            bp = max(pars, key=lambda p_: np.nanmean([tabs[(kind, p_)][s_] for s_ in others]))
            chosen[hs] = bp
            v.append(tabs[(kind, bp)][hs])
        m_, l_, h_ = boot_mean(v, rng, a.n_boot)
        res[kind] = dict(mean=m_, lo=l_, hi=h_, chosen=chosen)
        print(f"  {kind:4s} nested mean AUC {m_:.3f} [{l_:.3f}, {h_:.3f}]; chosen parameter per held-out series: {chosen}")
    shape = "LINEAR IS ENOUGH"
    if res["CAP"]["mean"] >= res["LIN"]["mean"] + 0.02 and res["CAP"]["mean"] >= res["PEAK"]["mean"]:
        shape = "CAP"
    elif res["PEAK"]["mean"] >= res["LIN"]["mean"] + 0.02:
        shape = "PEAK"
    print("READING A3 (as declared): SHAPE: " + shape)
    out["A3"] = res
    out["reading_A"] = dict(saturation=sat, shape=shape)

    # ---------------- Part D (needs UB, computed first) ----------------
    ub = float(np.percentile(logp[ev & (lab == "A")], 90))
    print(f"\nUB = 90th percentile of logP among labelled A compounds of the evaluation series = {ub:.2f}")
    out["UB"] = ub
    print("\nPART D: within-cluster concordance of logP (Butina clusters inside each evaluation series, similarity >= 0.40)")
    dv, dvc, ncl = [], [], 0
    for s_ in elig:
        ix = np.where(ser == s_)[0]
        cl = butina_sim([fps[i] for i in ix], 0.40)
        c1, w1 = conc(logp[ix], lab[ix], cl)
        c2, _ = conc(np.minimum(logp[ix], ub), lab[ix], cl)
        mixed = sum(1 for c_ in np.unique(cl) if ((lab[ix][cl == c_] == "A").any() and (lab[ix][cl == c_] == "I").any()))
        ncl += mixed
        print(f"  {s_:26s} clusters with A and I {mixed:3d}  weight {int(w1):5d}  concordance {c1:.3f}  capped {c2:.3f}")
        if w1 > 0:
            dv.append(c1)
            dvc.append(c2)
    m1, l1, h1 = boot_mean(dv, rng, a.n_boot)
    m2, l2, h2 = boot_mean(dvc, rng, a.n_boot)
    if m1 >= 0.60 and l1 > 0.50:
        rd = "STAGE 2 SUPPORTED WITHIN CLUSTERS"
    elif m1 >= 0.55:
        rd = "WEAK"
    else:
        rd = "NOT SUPPORTED"
    print(f"  mean concordance {m1:.3f} [{l1:.3f}, {h1:.3f}] over {len(dv)} series ({ncl} mixed clusters); capped at UB {m2:.3f} [{l2:.3f}, {h2:.3f}]")
    print("READING D (as declared): " + rd)
    out["D"] = dict(mean=m1, lo=l1, hi=h1, capped=m2, capped_lo=l2, capped_hi=h2, n_series=len(dv), mixed_clusters=ncl, reading=rd)

    # ---------------- Parts B and C ----------------
    fnv = R / "phase3_table_newC2.csv"
    if not fnv.exists():
        print("\nParts B and C skipped: reports\\phase3_table_newC2.csv not found")
    else:
        vt0 = pd.read_csv(fnv)
        vt0 = vt0.sort_values("rank_best").reset_index(drop=True)
        vs, keep = [], []
        for i_, s_ in enumerate(vt0["smiles"]):
            m_ = standardize(s_) if isinstance(s_, str) else None
            if m_ is not None:
                vs.append(Chem.MolToSmiles(m_))
                keep.append(i_)
        vt0 = vt0.iloc[keep].reset_index(drop=True)
        vt0["logP"] = [Crippen.MolLogP(Chem.MolFromSmiles(s_)) for s_ in vs]
        vt0["smi_std"] = vs
        cols = [c_ for c_ in vt0.columns if re.search(r"herg|bbb|pgp|efflux|flag|tier", c_, re.I)]
        print(f"\nPART B: flag-like columns in the vendor table (top 500 by rank_best): {cols}")
        t5 = vt0.head(500).copy()
        q = pd.qcut(t5["logP"].rank(method="first"), 3, labels=["low", "mid", "high"])
        bres = {}
        for c_ in cols:
            col = t5[c_]
            col_n = pd.to_numeric(col.astype(str).map(lambda x: {"True": 1, "False": 0}.get(x, x)), errors="coerce")
            if col_n.notna().sum() < 20:
                print(f"  {c_}: non-numeric or too few values; skipped")
                continue
            rho = spearmanr(t5["logP"], col_n, nan_policy="omit")[0]
            isbin = set(col_n.dropna().unique()) <= {0.0, 1.0}
            rates = {k_: float(col_n[q == k_].mean()) for k_ in ("low", "mid", "high")} if isbin else {}
            bres[c_] = dict(spearman=float(rho), tercile_rate=rates, binary=bool(isbin))
            print(f"  {c_:28s} Spearman with logP {rho:+.3f}" + (f"  rate low/mid/high {rates['low']:.2f}/{rates['mid']:.2f}/{rates['high']:.2f}" if isbin else "  (not 0/1)"))
        hc = [c_ for c_ in bres if re.search("herg", c_, re.I)]
        if not hc:
            rdB = "NOT AVAILABLE (no hERG column in the table)"
        else:
            hit = False
            for c_ in hc:
                b_ = bres[c_]
                if (b_["binary"] and b_["tercile_rate"]["high"] - b_["tercile_rate"]["low"] >= 0.10) or b_["spearman"] >= 0.20:
                    hit = True
            rdB = "CONFLICT" if hit else "NO CLEAR CONFLICT"
        print("READING B (as declared): " + rdB)
        out["B"] = dict(columns=cols, stats=bres, reading=rdB)

        print(f"\nPART C: fixed selection rule on the top {TOP_UNIVERSE} by rank_best (UB {ub:.2f}, K {K_CLUSTERS} clusters)")
        vt = vt0.head(TOP_UNIVERSE).reset_index(drop=True)
        vf = [gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in vt["smi_std"]]
        vt["cluster"] = butina_sim(vf, 0.40)
        if "n_flags" in vt.columns:
            vt["eligible"] = pd.to_numeric(vt["n_flags"], errors="coerce").fillna(99) == 0
            print("  eligibility: n_flags == 0 (column found)")
        else:
            vt["eligible"] = True
            print("  eligibility: all members (no n_flags column in the table)")
        cord = vt.groupby("cluster")["rank_best"].min().sort_values().index
        rows = []
        for c_ in cord:
            g = vt[(vt["cluster"] == c_)]
            ge = g[g["eligible"]]
            if ge.empty:
                continue
            base = ge.sort_values("rank_best").iloc[0]
            inw = ge[ge["logP"] <= ub]
            if len(inw):
                pick = inw.sort_values(["logP", "rank_best"], ascending=[False, True]).iloc[0]
                why = "highest logP within window"
            else:
                pick = base
                why = "no eligible member within the logP window: best rank_best"
            rows.append(dict(cluster=int(c_), size=int(len(g)), n_eligible=int(len(ge)), pick_smiles=pick["smi_std"], pick_rank_best=float(pick["rank_best"]), pick_logP=float(pick["logP"]),
                             pick_n_flags=pick["n_flags"] if "n_flags" in pick.index else np.nan, baseline_smiles=base["smi_std"], baseline_rank_best=float(base["rank_best"]),
                             baseline_logP=float(base["logP"]), differs=bool(pick["smi_std"] != base["smi_std"]), reason=why))
            if len(rows) >= K_CLUSTERS:
                break
        sel = pd.DataFrame(rows)
        sel.to_csv(R / "e217_cro_selection.csv", index=False)
        act = int(((sel["size"] >= 2) & sel["differs"]).sum())
        print(f"  clusters selected {len(sel)}; picks differing from the baseline {int(sel['differs'].sum())}; stage 2 changed the pick in {act} clusters of size >= 2 ({int((sel['size'] >= 2).sum())} such clusters among the selected)")
        print(f"  logP of picks: median {sel['pick_logP'].median():.2f}, 90th pct {sel['pick_logP'].quantile(0.9):.2f}; baseline: median {sel['baseline_logP'].median():.2f}, 90th pct {sel['baseline_logP'].quantile(0.9):.2f}")
        print(f"  reasons: {sel['reason'].value_counts().to_dict()}")
        out["C"] = dict(clusters=len(sel), differs=int(sel["differs"].sum()), stage2_acted=act, pick_median_logP=float(sel["pick_logP"].median()), baseline_median_logP=float(sel["baseline_logP"].median()))
        print("  wrote reports\\e217_cro_selection.csv")
    (R / "e217_result.json").write_text(json.dumps(out, indent=1, default=str))
    print("wrote reports\\e217_result.json")


if __name__ == "__main__":
    main()
