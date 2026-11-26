#!/usr/bin/env python
"""
E219 (declared in docs/experiment_log.md BEFORE it is run): A STRATIFIED PROSPECTIVE CRO DESIGN THAT ALSO TESTS THE LIPOPHILICITY TREND, with a power calculation, fixed BEFORE any compound is ordered. Production models untouched; no gate moves; nothing adopted as a model; the design is a procedure, its outcome is the only independent evidence the project can obtain. Needs reports\\phase3_table_newC2.csv and scripts\\e214_series_trained_biohaven.py (butina_sim).
QUESTION the CRO result answers: among shortlisted chemotypes, are compounds with logP in the labelled-active window (GATE 4.0 <= Crippen logP <= UB 5.45, UB from E217/E218) more often confirmed openers than compounds below the gate (logP < 4.0)? (E217/E218: labelled series say yes; the shortlist is mostly below the gate; computation cannot settle it.)
DESIGN (fixed here). Universe = top 500 by rank_best of the table; ELIGIBLE = n_flags == 0; Butina clusters (Morgan r2 2048, Tanimoto >= 0.40) on the universe. Per cluster: HIGH candidate = the eligible member with the best rank_best among those with GATE <= logP <= UB; LOW candidate = the eligible member with the best rank_best among those with logP < GATE. N per stratum = 20 (40 compounds in total; --n-per-stratum changes it and must be logged). Step 1 MATCHED PAIRS: clusters having both a HIGH and a LOW candidate, ordered by the WORSE (larger) rank_best of the two, the first N form N pairs (one HIGH and one LOW compound from the same chemotype cluster, the cleanest contrast). Step 2: if fewer than N matched clusters exist, the remaining slots of each stratum are filled by UNMATCHED clusters (HIGH-only clusters fill HIGH, LOW-only clusters fill LOW, each ordered by the candidate's rank_best; a cluster is used once). No other choice is made by hand; no compound is replaced after the table is written, except for availability: an unavailable compound is replaced by the next candidate of the same stratum by the same order, and the replacement is logged.
Written: reports\\e219_cro_design.csv (compound, stratum, pair id or UNMATCHED, cluster, rank_best, logP, herg_p, pgp_p, n_flags, MW if available). Reported: matched pairs available in the top 500 (and in the top 1000, sensitivity), the balance of the two strata (mean and standardised difference of rank_best, logP, herg_p, pgp_p, n_flags), the median within-pair logP and rank difference.
POWER (computed, scenarios stated, not estimates of the truth): hit rate LOW p_low in {0.02, 0.05, 0.10}; hit rate HIGH = p_low x ratio, ratio in {1 (null), 1.5, 2, 3, 5}; primary test = one-sided Fisher exact on the two strata, rejecting at p <= 0.10 with hits(HIGH) > hits(LOW) (exact enumeration of the binomial outcomes); secondary = exact one-sided paired test (binomial on discordant pairs, same alpha) under independence within a pair (an assumption; positive correlation inside a chemotype would change it). Printed: power at the chosen N per stratum, and the smallest N per stratum in {10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300} reaching 80 % power; the type I error at ratio 1.
DECISION RULES (fixed before any order). HIT = a confirmed concentration-response in the CRO KCNQ2 assay with EC50 <= 10 uM (the same cut-off as the A label), reproduced in an independent run and absent in the parental / null cell line (the assay format, flux or patch, is stated before ordering; hits go to a W236L counter-test, reported not counted). With h_H and h_L the hits of the two strata: TREND SUPPORTED if h_H > h_L and the one-sided Fisher p <= 0.10; TREND REVERSED if h_L > h_H and the reversed one-sided Fisher p <= 0.10; otherwise INCONCLUSIVE, reported with the power of this design (never read as 'no effect'). Whatever the split, the total hits among the 40 are reported as the first prospective hit rate of the shortlist procedure (the HTS base rate in the development data is about 1.3 %); zero hits in 40 is reported as such (probability of zero hits at a true rate of 5 % is 0.13). No model, gate or ranking is changed by the outcome without a new declaration.
Predictions (mine, blind): matched clusters in the top 500 fewer than 20 (65 %); standardised difference of rank_best between strata below 0.5 in absolute value (60 %); at N = 20 per stratum the power at p_low 0.05 and ratio 2 is below 30 % (85 %); the N per stratum for 80 % power at p_low 0.05 and ratio 2 is above 100 (75 %); the type I error at ratio 1 is at or below 0.10 for all scenarios (95 %, exact test).
Caveats: the strata differ in logP by construction and so also in other properties (reported, not matched); eligibility (n_flags == 0) removes P-gp/hERG-flagged compounds that are mostly the lipophilic ones (E217), so the HIGH stratum is flag-free by selection, as is LOW; W and C are chemotype recognisers, so a hit rate near zero in both strata would be informative about the models, not about lipophilicity; 20 per stratum detects only large differences (see the power table).
Refuses to run twice (reports\\e219_result.json) without --force-rescore.
Usage: python scripts\\e219_stratified_cro_design.py
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator
from scipy.stats import binom, hypergeom

from chem_utils import standardize
from common import DIRS, ensure_directories
from e214_series_trained_biohaven import butina_sim

RDLogger.DisableLog("rdApp.*")
GATE, UB = 4.0, 5.45
ALPHA = 0.10
PLOWS = [0.02, 0.05, 0.10]
RATIOS = [1.0, 1.5, 2.0, 3.0, 5.0]
NGRID = [10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300]


def fisher_power(n, pL, pH):
    """exact power of the one-sided Fisher test (H > L) at ALPHA; two strata of n"""
    h = np.arange(n + 1)
    pmfH, pmfL = binom.pmf(h, n, pH), binom.pmf(h, n, pL)
    pw = 0.0
    for hh in range(1, n + 1):
        for hl in range(0, hh):
            if hypergeom.sf(hh - 1, 2 * n, hh + hl, n) <= ALPHA:
                pw += pmfH[hh] * pmfL[hl]
    return float(pw)


def mcnemar_power(n, pL, pH):
    """exact power of the one-sided paired test on discordant pairs, independence within a pair"""
    pa, pb = pH * (1 - pL), pL * (1 - pH)
    pc = 1 - pa - pb
    pw = 0.0
    from scipy.stats import multinomial
    for a_ in range(1, n + 1):
        for b_ in range(0, min(a_, n - a_ + 0) + 1):
            if a_ + b_ > n or b_ >= a_:
                continue
            if binom.sf(a_ - 1, a_ + b_, 0.5) <= ALPHA:
                pw += multinomial.pmf([a_, b_, n - a_ - b_], n, [pa, pb, pc])
    return float(pw)


def smd(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = np.sqrt((np.nanvar(x, ddof=1) + np.nanvar(y, ddof=1)) / 2)
    return float((np.nanmean(x) - np.nanmean(y)) / s) if s > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-stratum", type=int, default=20)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e219_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e219_result.json exists: E219 already ran (--force-rescore needs a logged reason)")
    N = a.n_per_stratum
    vt0 = pd.read_csv(R / "phase3_table_newC2.csv").sort_values("rank_best").reset_index(drop=True)
    vs, keep = [], []
    for i_, s_ in enumerate(vt0["smiles"]):
        m_ = standardize(s_) if isinstance(s_, str) else None
        if m_ is not None:
            vs.append(Chem.MolToSmiles(m_))
            keep.append(i_)
    vt0 = vt0.iloc[keep].reset_index(drop=True)
    vt0["smi_std"] = vs
    vt0["logP"] = [Crippen.MolLogP(Chem.MolFromSmiles(s_)) for s_ in vs]
    vt0["MW"] = [Descriptors.MolWt(Chem.MolFromSmiles(s_)) for s_ in vs]
    nf = pd.to_numeric(vt0["n_flags"], errors="coerce").fillna(99) if "n_flags" in vt0.columns else pd.Series(0, index=vt0.index)
    vt0["eligible"] = nf == 0
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = dict(N=N, GATE=GATE, UB=UB, alpha=ALPHA)

    def candidates(top):
        t = top.copy().reset_index(drop=True)
        t["cluster"] = butina_sim([gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in t["smi_std"]], 0.40)
        rows = []
        for c_, g in t.groupby("cluster"):
            ge = g[g["eligible"]]
            hi = ge[(ge["logP"] >= GATE) & (ge["logP"] <= UB)].sort_values("rank_best")
            lo = ge[ge["logP"] < GATE].sort_values("rank_best")
            rows.append(dict(cluster=int(c_), hi=hi.iloc[0] if len(hi) else None, lo=lo.iloc[0] if len(lo) else None))
        return rows

    cand500 = candidates(vt0.head(500))
    matched = sorted([c_ for c_ in cand500 if c_["hi"] is not None and c_["lo"] is not None], key=lambda c_: max(c_["hi"]["rank_best"], c_["lo"]["rank_best"]))
    cand1000 = candidates(vt0.head(1000))
    m1000 = sum(1 for c_ in cand1000 if c_["hi"] is not None and c_["lo"] is not None)
    print(f"eligible compounds in the top 500: {int(vt0.head(500)['eligible'].sum())}; clusters {len(cand500)}; matched clusters (HIGH and LOW candidate) {len(matched)} (top 1000 sensitivity: {m1000})")
    out["matched_500"], out["matched_1000"] = len(matched), m1000
    rows = []
    used = set()
    for k_, c_ in enumerate(matched[:N]):
        for st, key in (("HIGH", "hi"), ("LOW", "lo")):
            rows.append(dict(stratum=st, pair=f"P{k_ + 1:02d}", cluster=c_["cluster"], rec=c_[key]))
        used.add(c_["cluster"])
    nH = nL = min(N, len(matched))
    hi_only = sorted([c_ for c_ in cand500 if c_["hi"] is not None and c_["lo"] is None and c_["cluster"] not in used], key=lambda c_: c_["hi"]["rank_best"])
    lo_only = sorted([c_ for c_ in cand500 if c_["lo"] is not None and c_["hi"] is None and c_["cluster"] not in used], key=lambda c_: c_["lo"]["rank_best"])
    for c_ in hi_only[:max(0, N - nH)]:
        rows.append(dict(stratum="HIGH", pair="UNMATCHED", cluster=c_["cluster"], rec=c_["hi"]))
    for c_ in lo_only[:max(0, N - nL)]:
        rows.append(dict(stratum="LOW", pair="UNMATCHED", cluster=c_["cluster"], rec=c_["lo"]))
    des = pd.DataFrame([dict(stratum=r_["stratum"], pair=r_["pair"], cluster=r_["cluster"], smiles=r_["rec"]["smi_std"], rank_best=float(r_["rec"]["rank_best"]), logP=float(r_["rec"]["logP"]),
                             MW=float(r_["rec"]["MW"]), herg_p=r_["rec"].get("herg_p", np.nan), pgp_p=r_["rec"].get("pgp_p", np.nan), n_flags=r_["rec"].get("n_flags", np.nan)) for r_ in rows])
    des.to_csv(R / "e219_cro_design.csv", index=False)
    nh, nl = int((des["stratum"] == "HIGH").sum()), int((des["stratum"] == "LOW").sum())
    print(f"design: HIGH {nh}, LOW {nl} compounds; matched pairs {int((des['pair'] != 'UNMATCHED').sum() // 2)}")
    if nh < N or nl < N:
        print(f"WARNING: a stratum has fewer than N = {N} compounds in the top 500 (HIGH {nh}, LOW {nl}); report this in the log")
    H, L = des[des["stratum"] == "HIGH"], des[des["stratum"] == "LOW"]
    print("balance of the strata (mean HIGH / mean LOW / standardised difference):")
    bal = {}
    for c_ in ("rank_best", "logP", "MW", "herg_p", "pgp_p", "n_flags"):
        x, y = pd.to_numeric(H[c_], errors="coerce"), pd.to_numeric(L[c_], errors="coerce")
        bal[c_] = dict(high=float(x.mean()), low=float(y.mean()), smd=smd(x, y))
        print(f"  {c_:10s} {bal[c_]['high']:8.2f} / {bal[c_]['low']:8.2f}   SMD {bal[c_]['smd']:+.2f}")
    out["balance"] = bal
    pr = des[des["pair"] != "UNMATCHED"]
    if len(pr):
        pv = pr.pivot(index="pair", columns="stratum", values=["logP", "rank_best"])
        dl, dr = (pv["logP"]["HIGH"] - pv["logP"]["LOW"]), (pv["rank_best"]["HIGH"] - pv["rank_best"]["LOW"])
        print(f"within-pair differences (HIGH - LOW): logP median {dl.median():+.2f}, rank_best median {dr.median():+.0f}")
        out["pair_diff"] = dict(logP=float(dl.median()), rank=float(dr.median()))

    print(f"\nPOWER (one-sided, alpha {ALPHA}); chosen N per stratum = {N}")
    pw_rows = []
    for pL in PLOWS:
        for r_ in RATIOS:
            pH = min(1.0, pL * r_)
            pN = fisher_power(N, pL, pH)
            need = next((n_ for n_ in NGRID if fisher_power(n_, pL, pH) >= 0.80), None) if r_ > 1 else None
            pm = mcnemar_power(N, pL, pH)
            pw_rows.append(dict(p_low=pL, ratio=r_, p_high=pH, power_fisher_at_N=pN, power_paired_at_N=pm, n_for_80pct=need if need is not None else (">300" if r_ > 1 else "-")))
            print(f"  p_low {pL:.2f} ratio {r_:3.1f} (p_high {pH:.3f}): Fisher power at N {pN:.3f}, paired {pm:.3f}; N per stratum for 80 % power: {pw_rows[-1]['n_for_80pct']}" + ("   <- type I error" if r_ == 1 else ""))
    pd.DataFrame(pw_rows).to_csv(R / "e219_power.csv", index=False)
    out["power"] = pw_rows
    out["p_zero_hits_at_5pct_N40"] = float(0.95 ** (nh + nl))
    print(f"probability of zero hits in {nh + nl} compounds at a true rate of 5 %: {0.95 ** (nh + nl):.3f}")
    (R / "e219_result.json").write_text(json.dumps(out, indent=1, default=str))
    print("wrote reports\\e219_cro_design.csv, e219_power.csv, e219_result.json")


if __name__ == "__main__":
    main()
