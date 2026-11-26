#!/usr/bin/env python
"""
E227 (declared in docs/experiment_log.md BEFORE it is run): FREEZE THE LABEL-FREE ROUTER OF E226 AND TEST TWO NON-ROUTING RULES (MIX, UNION OF RANKINGS) - all computational, no laboratory needed for the parts run here. Nothing adopted; production untouched; no gate moves; no order is placed.
FROZEN ROUTER (declared now): for a family of compounds, IND2 = Spearman correlation of Crippen logP with heavy-atom count over ALL compounds of the family, no labels used. If IND2 > 0.649 the family is ROUTED to the learned arm S_ORD, otherwise to LOGP (higher logP = better, capped at logP 5.45 in any selection). 0.649 is the threshold the E226 nested router chose in 9 of its 12 folds (the others 0.578-0.668). The rule is not refitted in this script.
PART 1 (retrospective, existing numbers; reports\\e226_compound_scores.csv from E226 plus IND2 of the 12 series recomputed from the extraction file with the E216 cleaning, all compounds including G): for each of the 12 series and each selection fraction f in (0.05, 0.10, 0.20) [primary f = 0.10]: m = max(2, round(f x n)); UNION = top-m by LOGP united with top-m by S_ORD (size u, m <= u <= 2m); comparators at the SAME size u: top-u by LOGP, by S_ORD, by MIX (mean of within-series percentile ranks of LOGP and S_ORD) and, descriptive and in-sample (the threshold was fitted on these series), by the frozen ROUTER. Metric = precision (share of actives in the selected set), equal-weight mean over series, paired bootstrap over series 5,000; also the worst series (minimum enrichment = precision / base rate). READING 1 (UNION, per f): UNION BEATS if UNION - the best fixed rule among (LOGP, S_ORD, MIX), chosen by mean precision at the same size, >= +0.02 with paired lower bound > 0; UNION GUARDS if it does not beat but its worst-series enrichment is above that of both single arms (it protects against the arm that fails on a family); otherwise NO ADVANTAGE. READING 2 (MIX): MIX BEATS the better single arm at the same size by >= +0.02 with lower bound > 0, WITHIN if the mean difference is inside +/-0.02, WORSE if <= -0.02. Part 0 of E226 already shows the AUC of MIX (0.712 vs S_ORD 0.720 and LOGP 0.690).
PART 2 (design proposal, label-free, descriptive; needs reports\\phase3_table_newC2.csv): vendor rows in rank order (top 1000), standardised, clusters by Butina Tanimoto >= 0.40 as in E219; families = clusters with >= 8 members; for each family IND2 over all its members and the frozen route. S_ORD for vendor compounds: the E222 specialist regressor (HGB, same settings) trained on all 18 training series (the features centred within a family at prediction time). For the first 20 families in order of their best rank_best: all picks are made among the eligible (n_flags == 0) members with logP not above 5.45 (the E218 upper bound, applied to every arm): LOGP PICK = the highest logP; S_ORD PICK = the highest S_ORD; MIX PICK = the highest mean rank; written to reports\\e227_vendor_families.csv with IND2, route, and the number of families where the two picks differ (when they coincide the family contributes one compound). This is a CANDIDATE DESIGN for a prospective within-family comparison of the two arms (each family a paired comparison); the power of a paired contrast is stated: only families with DIFFERENT picks are informative.
Blind predictions (mine; compound-level numbers not seen): READING 1 at f = 0.10: NO ADVANTAGE 55 %, UNION GUARDS 25 %, UNION BEATS 20 %; READING 2: WITHIN 60 %, WORSE 25 %, BEATS 15 %; Part 2: 25-50 % of the vendor families route to S_ORD; the two picks differ in >= 60 % of the 20 families.
Caveats: Part 1 reuses the 12 series that carried the whole chain E216-E226 (many looks); the router threshold is in-sample there; precision with 5-145 A/I compounds per series is noisy (Qian: m = 2-5); union size varies; Part 2 is a design, not a result: S_ORD was trained on patent and paper series and has never been validated on vendor compounds; IND2 on a vendor cluster reflects the library, not an SAR series.
Usage: python scripts\\e227_union_mix_router_design.py     (needs reports\\e226_compound_scores.csv, all_extractions_combined.csv, phase3_table_newC2.csv, scripts\\e223b_qian2024_series.py, e214 helpers; a few minutes)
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from e214_series_trained_biohaven import butina_sim
from e223b_qian2024_series import HGB, MERGE, ORD, SERIES, centre, rd_desc
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
THRESH = 0.649
UB = 5.45
MIN_FAM = 8
N_FAM = 20
FRACS = (0.05, 0.10, 0.20)
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def rank(x):
    return pd.Series(np.asarray(x, float)).rank(pct=True).to_numpy()


def top(score, n):
    return set(np.argsort(-np.asarray(score, float), kind="stable")[:n].tolist())


def boot_diff(a_, b_, rng, n):
    dv = np.asarray(a_, float) - np.asarray(b_, float)
    dv = dv[np.isfinite(dv)]
    bs = [rng.choice(dv, len(dv)).mean() for _ in range(n)]
    return float(dv.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def clean_all(R):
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
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e227_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e227_result.json exists: E227 already ran (--force-rescore needs a logged reason)")
    rng = np.random.default_rng(227)
    res = {}
    # ---------------- Part 1 ----------------
    T = pd.read_csv(R / "e226_compound_scores.csv")
    d = clean_all(R)
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    ind2 = {}
    for s_ in T["series"].unique():
        if s_ == "QIAN2024":
            qm = [standardize(x[1]) for x in SERIES]
            lp = np.array([Crippen.MolLogP(m_) for m_ in qm])
            ha = np.array([m_.GetNumHeavyAtoms() for m_ in qm], float)
        else:
            g = d[d["series"] == s_]
            ms = [Chem.MolFromSmiles(x) for x in g["smiles"]]
            lp = np.array([Crippen.MolLogP(m_) for m_ in ms])
            ha = np.array([m_.GetNumHeavyAtoms() for m_ in ms], float)
        ind2[s_] = float(spearmanr(lp, ha)[0])
    sers = list(dict.fromkeys(T["series"]))
    print("IND2 per series and frozen route (threshold {:.3f}):".format(THRESH))
    for s_ in sers:
        print(f"  {s_:26s} IND2 {ind2[s_]:+.3f}  -> {'S_ORD' if ind2[s_] > THRESH else 'LOGP'}")
    res["ind2"] = ind2
    resP1 = {}
    for f in FRACS:
        rows = []
        for s_ in sers:
            g = T[T["series"] == s_].reset_index(drop=True)
            y = (g["label"] == "A").to_numpy().astype(int)
            n = len(g)
            lg, so = g["logp"].to_numpy(), g["s_ord"].to_numpy()
            mix = (rank(lg) + rank(so)) / 2
            m = max(2, int(round(f * n)))
            un = sorted(top(lg, m) | top(so, m))
            u = len(un)
            base = y.mean()
            sel = {"UNION": un, "LOGP": sorted(top(lg, u)), "S_ORD": sorted(top(so, u)), "MIX": sorted(top(mix, u)), "ROUTER": sorted(top(so if ind2[s_] > THRESH else lg, u))}
            rows.append(dict(series=s_, base=base, u=u, **{k: float(y[v].mean()) for k, v in sel.items()}))
        B = pd.DataFrame(rows)
        for k in ("UNION", "LOGP", "S_ORD", "MIX", "ROUTER"):
            B["enr_" + k] = B[k] / B["base"]
        sb = ["LOGP", "S_ORD", "MIX"][int(np.argmax([B["LOGP"].mean(), B["S_ORD"].mean(), B["MIX"].mean()]))]   # the best FIXED rule by mean precision (not a per-series oracle)
        dU, loU, hiU = boot_diff(B["UNION"], B[sb], rng, a.n_boot)
        worst = {k: float(B["enr_" + k].min()) for k in ("UNION", "LOGP", "S_ORD", "MIX", "ROUTER")}
        r1 = "UNION BEATS" if (dU >= 0.02 and loU > 0) else ("UNION GUARDS" if worst["UNION"] > max(worst["LOGP"], worst["S_ORD"]) else "NO ADVANTAGE")
        single = "LOGP" if B["LOGP"].mean() >= B["S_ORD"].mean() else "S_ORD"
        dM, loM, hiM = boot_diff(B["MIX"], B[single], rng, a.n_boot)
        r2 = "MIX BEATS" if (dM >= 0.02 and loM > 0) else ("MIX WORSE" if dM <= -0.02 else "WITHIN")
        print(f"\nPART 1, f = {f:.2f}{' (primary)' if abs(f - 0.10) < 1e-9 else ''}: mean selected size {B['u'].mean():.1f}; mean precision UNION {B['UNION'].mean():.3f} LOGP {B['LOGP'].mean():.3f} S_ORD {B['S_ORD'].mean():.3f} MIX {B['MIX'].mean():.3f} ROUTER(in-sample) {B['ROUTER'].mean():.3f}; base {B['base'].mean():.3f}")
        print(f"   worst-series enrichment: UNION {worst['UNION']:.2f} LOGP {worst['LOGP']:.2f} S_ORD {worst['S_ORD']:.2f} MIX {worst['MIX']:.2f} ROUTER {worst['ROUTER']:.2f}")
        print(f"   READING 1: UNION - best fixed rule at equal size {dU:+.3f} [{loU:+.3f}, {hiU:+.3f}] -> {r1}")
        print(f"   READING 2: MIX - always-{single} {dM:+.3f} [{loM:+.3f}, {hiM:+.3f}] -> {r2}")
        resP1[str(f)] = dict(union=float(B["UNION"].mean()), reading1=r1, reading2=r2, d_union=[dU, loU, hiU], d_mix=[dM, loM, hiM], worst=worst, best_single=sb)
    res["part1"] = resP1
    # ---------------- Part 2 ----------------
    vt = pd.read_csv(R / "phase3_table_newC2.csv").sort_values("rank_best").reset_index(drop=True)
    vs, keep = [], []
    for i_, s_ in enumerate(vt["smiles"]):
        m_ = standardize(s_) if isinstance(s_, str) else None
        if m_ is not None:
            vs.append(Chem.MolToSmiles(m_))
            keep.append(i_)
    vt = vt.iloc[keep].reset_index(drop=True)
    vt["smi_std"] = vs
    vt = vt.head(1000).reset_index(drop=True)
    mols = [Chem.MolFromSmiles(s_) for s_ in vt["smi_std"]]
    vt["logP"] = [Crippen.MolLogP(m_) for m_ in mols]
    vt["HA"] = [m_.GetNumHeavyAtoms() for m_ in mols]
    nf = pd.to_numeric(vt["n_flags"], errors="coerce").fillna(99) if "n_flags" in vt.columns else pd.Series(0, index=vt.index)
    vt["eligible"] = nf == 0
    vt["cluster"] = butina_sim([GEN.GetFingerprint(m_) for m_ in mols], 0.40)
    # S_ORD trained on all training series
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    for c_ in "AGI":
        if c_ not in cnt.columns:
            cnt[c_] = 0
    trn = set(cnt.index[(cnt["A"] >= 1) & (cnt["I"] >= 1)])
    dt = d[d["series"].isin(trn)].reset_index(drop=True)
    RD = rd_desc([Chem.MolFromSmiles(s_) for s_ in dt["smiles"]])
    okc = [c_ for c_ in RD.columns if RD[c_].notna().mean() > 0.99 and RD[c_].std() > 1e-8]
    med = RD[okc].median()
    scl = StandardScaler().fit(RD[okc].fillna(med).to_numpy(float))
    Xtr = np.clip(scl.transform(RD[okc].fillna(med).to_numpy(float)), -6, 6)
    ser = dt["series"].to_numpy()
    ordy = np.array([ORD[x] for x in dt["label"]], float)
    w = 1.0 / np.sqrt(pd.Series(ser).map(pd.Series(ser).value_counts()).to_numpy())
    so = HistGradientBoostingRegressor(**HGB).fit(centre(Xtr, ser), centre(ordy[:, None], ser)[:, 0], sample_weight=w)
    RDv = rd_desc(mols)
    Xv = np.clip(scl.transform(RDv[okc].fillna(med).to_numpy(float)), -6, 6)
    vt["s_ord"] = so.predict(centre(Xv, vt["cluster"].to_numpy()))
    fam = []
    for c_, g in vt.groupby("cluster"):
        if len(g) < MIN_FAM:
            continue
        r_ = float(spearmanr(g["logP"], g["HA"])[0]) if g["logP"].nunique() > 2 and g["HA"].nunique() > 2 else float("nan")
        fam.append(dict(cluster=int(c_), n=len(g), best_rank=float(g["rank_best"].min()), IND2=r_, route=("S_ORD" if r_ > THRESH else "LOGP") if np.isfinite(r_) else "NA"))
    F = pd.DataFrame(fam).sort_values("best_rank").reset_index(drop=True)
    print(f"\nPART 2: vendor top 1000: clusters {vt['cluster'].nunique()}, families (>= {MIN_FAM} members) {len(F)}; routed to S_ORD {int((F['route'] == 'S_ORD').sum())}, to LOGP {int((F['route'] == 'LOGP').sum())}, undefined {int((F['route'] == 'NA').sum())}")
    rows = []
    for _, fr in F.head(N_FAM).iterrows():
        g = vt[(vt["cluster"] == fr["cluster"]) & vt["eligible"] & (vt["logP"] <= UB)].copy()
        if g.empty:
            continue
        lp_pick = g.sort_values("logP", ascending=False).iloc[0]
        so_pick = g.sort_values("s_ord", ascending=False).iloc[0]
        g["mix"] = (rank(g["logP"]) + rank(g["s_ord"])) / 2
        mx_pick = g.sort_values("mix", ascending=False).iloc[0]
        rows.append(dict(cluster=int(fr["cluster"]), n=int(fr["n"]), IND2=fr["IND2"], route=fr["route"], logp_pick=lp_pick["smi_std"], logp_pick_logP=lp_pick["logP"],
                         sord_pick=so_pick["smi_std"], sord_pick_logP=so_pick["logP"], mix_pick=mx_pick["smi_std"], differ=bool(lp_pick["smi_std"] != so_pick["smi_std"])))
    D = pd.DataFrame(rows)
    D.to_csv(R / "e227_vendor_families.csv", index=False)
    pd.set_option("display.width", 220)
    print(D[["cluster", "n", "IND2", "route", "logp_pick_logP", "sord_pick_logP", "differ"]].round(2).to_string(index=False))
    print(f"families written {len(D)}; the LOGP and S_ORD picks differ in {int(D['differ'].sum())} of {len(D)}; informative (different picks) families = {int(D['differ'].sum())}")
    res["part2"] = dict(families=len(F), routed_sord=int((F["route"] == "S_ORD").sum()), routed_logp=int((F["route"] == "LOGP").sum()), designed=len(D), differ=int(D["differ"].sum()))
    (R / "e227_result.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote reports\\e227_vendor_families.csv, e227_result.json")


if __name__ == "__main__":
    main()
