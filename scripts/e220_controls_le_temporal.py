#!/usr/bin/env python
"""
E220 (declared in docs/experiment_log.md BEFORE it is run): THREE LITERATURE-DRIVEN ADDITIONS, fixed before any compound is ordered. Production models untouched; no gate moves; nothing adopted as a model. Needs reports\\phase3_table_newC2.csv, reports\\e219_cro_design.csv, reports\\all_extractions_combined.csv, scripts\\e214_series_trained_biohaven.py, scripts\\gc_v2_decoys.py; Part C needs no date file: the date of a series is the year in its name (AMATO2011, ML213_2011, QI2011 -> 2011; BOCK2019 -> 2019; OSTACOLO2020 -> 2020; ARDP2022, MUSELLA2022 -> 2022; BIOHAVEN_WO2023... -> 2023); a series without a year in its name (BIOHAVEN_US12351559, whose measurements overlap the 2013-era Knopp patent, E209) is undated and takes no part in Part C; an optional reports\\series_dates.csv overrides or completes dates; --skip-dates skips Part C.
Literature basis: Zhu et al. J Med Chem 2013 (size-targeted ligand efficiency as hit criterion for virtual-screening hits); Gleeson et al. Nat Rev Drug Discov 2011 (in ChEMBL, mean potency rises with molecular mass and with logP; a 100 Da step moves potency more than a 1 log unit step of logP; promiscuity rises with logP; ion-channel therapeutic potency median pXC50 about 6.4); Chen et al. PLoS One 2019 (a model can look strong from ligand-property shortcuts alone: controls must carry the shortcut); Brown J Med Chem 2026 (diagnostic controls and train-test splits that separate transferable learning from retrieval of familiar chemistry; a heavy-atom-count-only baseline reaches AUC 0.63-0.71 under a protein-family hold-out; assay provenance as a confound; temporal splits are valuable but weak evidence of novelty alone).
PART A, LIGAND EFFICIENCY of the E219 design (idea 1). For each compound of reports\\e219_cro_design.csv and of the top 200 vendor compounds: heavy-atom count HA; the EC50 required for LE = 1.37 x pEC50 / HA to reach 0.30 and 0.35 (EC50 in uM = 10^(6 - LE x HA / 1.37)); the share of compounds that can reach LE 0.30 at EC50 <= 10 uM (HA <= 22) and the share for which LE 0.30 requires EC50 < 1 uM. Declared HIT RULE addition for E219 (fixed here): a hit is reported with its LE; the primary hit stays EC50 <= 10 uM; a hit is called LE-QUALIFIED when LE >= 0.30; the E219 reading is evaluated twice (all hits; LE-qualified hits) and both are reported. No effect on the E219 design itself.
PART B, MW-MATCHED PAIRS WITH A CONTROL ARM (idea 2, fixes the E219 confound of molecular mass; Gleeson). Same universe, eligibility and clusters as E219; a pair = the best-ranked eligible HIGH member (4.0 <= logP <= 5.45) and the best-ranked eligible LOW member (logP < 4.0) of one cluster whose heavy-atom counts differ by at most 3 (|dHA| <= 3; stated here, checked for the MW difference); pairs are ordered by the worse rank_best of the two; N = 20 pairs (--n-pairs); if fewer exist, the number is reported and no fill is made. CONTROL ARM: 20 compounds (--n-controls) drawn from the vendor table rows with rank_best above 1000 (not selected by W or C), eligible (n_flags == 0), not within Tanimoto 0.40 of any design compound or of each other; each control is the nearest unused neighbour (standardised Euclidean distance in logP and HA, random seed 220 for ties) of one design compound, alternating HIGH and LOW members of the pairs in pair order (control 1 matches HIGH of pair 1, control 2 LOW of pair 2, ...), so the controls reproduce the design's logP/size spread without model selection. Written: reports\\e220_design.csv (stratum, pair, ...), balance table (SMD for rank, logP, HA, MW, herg_p, pgp_p), matched-pair availability for the top 500 and top 1000 universes. POWER of the model-versus-control contrast (the contrast the first prospective test needs): one-sided Fisher at 0.10, n_model = 2 x pairs, n_control = 20, control hit rate in {0.01, 0.013, 0.03} (0.013 = the HTS dev base rate) and model hit rate in {0.05, 0.10, 0.15, 0.25}; also the HIGH-versus-LOW power at the achieved number of pairs. DECISION RULES added to E219 (fixed here): MODEL ENRICHED OVER CONTROLS if the model-arm hit rate exceeds the control rate with one-sided Fisher p <= 0.10; TREND SUPPORTED/REVERSED/INCONCLUSIVE for HIGH vs LOW as in E219; each reported with the power.
PART C, TEMPORAL SPLIT (idea 3). Series as in E216/E217 (evaluation series), each dated by the year in its name (see above; coarse by design: series of the same year are never used as each other's training data, so the three 2023 Biohaven patents form one block). For every evaluation series that has at least one dated evaluation series earlier than it, three arms are trained on the labelled compounds of the earlier series only (LOGP: no training, higher logP = active; PROP8_C: ridge alpha 1 on the 8 project properties centred within series; HGB_C: HistGradientBoostingRegressor depth 3, 200 iterations, learning rate 0.05, min leaf 20, on the centred standardised RDKit descriptors), and AUC A vs I inside the later series is measured (series with equal dates are not used as each other's training data). Summary: equal-weight mean over the test series with a series bootstrap (5,000); Biohaven-only and non-Biohaven reported. Reading (declared): LEARNED ADDS OVER LOGP if max(PROP8_C, HGB_C) - LOGP >= 0.03 and its bootstrap lower bound > 0.55; otherwise NO GAIN OVER LOGP. Caveats: with year-only dates the temporal contrast is mostly 'older papers (2011-2022) to the 2023 Biohaven patents' and 'older to newer papers', i.e. across companies, not within Biohaven; years from names are approximate; temporal splits are weak evidence of novelty alone (Brown 2026).
Predictions (mine, blind): A: share of E219 design compounds that can reach LE 0.30 at EC50 <= 10 uM (HA <= 22) below 20 % (80 %); B: MW-matched pairs (|dHA| <= 3) available in the top 500: fewer than 15 (60 %); the control-arm power for model 0.15 vs control 0.013 at 40 vs 20 compounds above 80 % (60 %); C: LOGP mean AUC 0.65-0.75 (65 %), LEARNED ADDS OVER LOGP (25 %); the Biohaven test series reach LOGP AUC >= 0.65 when trained on older papers (55 %).
Caveats: a control arm of 20 gives little power against a 1.3 % base rate unless the model arm exceeds about 15 %; the HTS base rate is for a different library; the controls cost 20 further compounds; LE for a compound needs a potency, so Part A is a requirement table, not a result.
Refuses to run twice (reports\\e220_result.json) without --force-rescore.
Usage: python scripts\\e220_controls_le_temporal.py
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import binom, hypergeom
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from e214_series_trained_biohaven import auc2, butina_sim

RDLogger.DisableLog("rdApp.*")
ORD = {"I": 0, "G": 1, "A": 2}
MERGE = {"AMATO2011_T1": "AMATO2011", "AMATO2011_T2": "AMATO2011", "AMATO2011_T3": "AMATO2011", "ML213_2011_T1": "ML213_2011", "ML213_2011_T2": "ML213_2011", "BIOHAVEN_WO2023164538": "BIOHAVEN_WO2023164536"}
GATE, UB, ALPHA = 4.0, 5.45, 0.10


def fpow(n1, n2, p1, p2):
    """exact power of the one-sided Fisher test (group1 > group2) at ALPHA"""
    h1, h2 = np.arange(n1 + 1), np.arange(n2 + 1)
    pm1, pm2 = binom.pmf(h1, n1, p1), binom.pmf(h2, n2, p2)
    pw = 0.0
    for a_ in range(1, n1 + 1):
        for b_ in range(0, n2 + 1):
            if a_ / n1 > b_ / n2 and hypergeom.sf(a_ - 1, n1 + n2, a_ + b_, n1) <= ALPHA:
                pw += pm1[a_] * pm2[b_]
    return float(pw)


def smd(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = np.sqrt((np.nanvar(x, ddof=1) + np.nanvar(y, ddof=1)) / 2)
    return float((np.nanmean(x) - np.nanmean(y)) / s) if s > 0 else float("nan")


def boot_mean(v, rng, n):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def le_table(smiles):
    ha = np.array([Chem.MolFromSmiles(s_).GetNumHeavyAtoms() for s_ in smiles], float)
    return ha, 10 ** (6 - 0.30 * ha / 1.37), 10 ** (6 - 0.35 * ha / 1.37)


def centre(X, grp):
    X = X.copy()
    for g_ in np.unique(grp):
        ix = grp == g_
        X[ix] = X[ix] - X[ix].mean(axis=0)
    return X


def load_labelled(R):
    raw = pd.read_csv(R / "all_extractions_combined.csv", dtype=str, keep_default_na=False)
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
    ls = d.groupby(["series", "key"])["label"].agg(lambda x: set(x))
    conf = {(s_, k_) for (s_, k_), v_ in ls.items() if len(v_) > 1}
    d = d[[(s_, k_) not in conf for s_, k_ in zip(d["series"], d["key"])]].drop_duplicates(["series", "key"]).reset_index(drop=True)
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    for c_ in "AGI":
        if c_ not in cnt.columns:
            cnt[c_] = 0
    elig = [s_ for s_ in cnt.index if cnt.loc[s_, "A"] >= 5 and cnt.loc[s_, "I"] >= 5]
    return d, cnt, elig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--n-controls", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--skip-dates", action="store_true", help="skip Part C (temporal split), which needs reports\\series_dates.csv; Parts A and B run unchanged and the output goes to e220_partial.json")
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e220_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e220_result.json exists: E220 already ran (--force-rescore needs a logged reason)")
    rng = np.random.default_rng(220)
    out = {}
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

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
    vt0["HA"] = [Chem.MolFromSmiles(s_).GetNumHeavyAtoms() for s_ in vs]
    vt0["MW"] = [Descriptors.MolWt(Chem.MolFromSmiles(s_)) for s_ in vs]
    nf = pd.to_numeric(vt0["n_flags"], errors="coerce").fillna(99) if "n_flags" in vt0.columns else pd.Series(0, index=vt0.index)
    vt0["eligible"] = nf == 0

    # ---------------- Part A ----------------
    print("PART A: ligand-efficiency requirements (LE = 1.37 x pEC50 / HA)")
    A = {}
    sets = {"vendor_top200": list(vt0.head(200)["smi_std"])}
    f219 = R / "e219_cro_design.csv"
    if f219.exists():
        sets["e219_design"] = [standardize(s_) and Chem.MolToSmiles(standardize(s_)) for s_ in pd.read_csv(f219)["smiles"]]
    for nm, sm in sets.items():
        ha, e30, e35 = le_table(sm)
        A[nm] = dict(n=len(sm), HA_median=float(np.median(ha)), HA_q10=float(np.percentile(ha, 10)), HA_q90=float(np.percentile(ha, 90)),
                     share_LE30_at_10uM=float((e30 >= 10).mean()), share_needs_below_1uM=float((e30 < 1).mean()),
                     EC50_required_LE30_median_uM=float(np.median(e30)), EC50_required_LE35_median_uM=float(np.median(e35)))
        x = A[nm]
        print(f"  {nm:14s} n {x['n']:4d}  HA median {x['HA_median']:.0f} (q10 {x['HA_q10']:.0f}, q90 {x['HA_q90']:.0f}); share that can reach LE 0.30 at EC50 <= 10 uM {x['share_LE30_at_10uM']:.2f}; share needing EC50 < 1 uM for LE 0.30 {x['share_needs_below_1uM']:.2f}; median EC50 required for LE 0.30 {x['EC50_required_LE30_median_uM']:.2f} uM, for LE 0.35 {x['EC50_required_LE35_median_uM']:.2f} uM")
    out["A"] = A

    # ---------------- Part B ----------------
    print("\nPART B: MW-matched pairs and control arm")

    def candidates(top):
        t = top.copy().reset_index(drop=True)
        t["cluster"] = butina_sim([gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in t["smi_std"]], 0.40)
        res = []
        for c_, g in t.groupby("cluster"):
            ge = g[g["eligible"]]
            hi = ge[(ge["logP"] >= GATE) & (ge["logP"] <= UB)].sort_values("rank_best")
            lo = ge[ge["logP"] < GATE].sort_values("rank_best")
            best = None
            for _, h in hi.iterrows():
                for _, l in lo.iterrows():
                    if abs(h["HA"] - l["HA"]) <= 3:
                        key = max(h["rank_best"], l["rank_best"])
                        if best is None or key < best[0]:
                            best = (key, h, l)
            if best is not None:
                res.append(dict(cluster=int(c_), key=best[0], hi=best[1], lo=best[2]))
        return sorted(res, key=lambda r_: r_["key"])

    c500, c1000 = candidates(vt0.head(500)), candidates(vt0.head(1000))
    print(f"  MW-matched (|dHA| <= 3) pairs available: top 500 {len(c500)}, top 1000 {len(c1000)}")
    out["B_pairs_500"], out["B_pairs_1000"] = len(c500), len(c1000)
    pairs = c500[:a.n_pairs]
    rows = []
    for k_, p_ in enumerate(pairs):
        for st, key in (("HIGH", "hi"), ("LOW", "lo")):
            r_ = p_[key]
            rows.append(dict(stratum=st, pair=f"P{k_ + 1:02d}", cluster=p_["cluster"], smiles=r_["smi_std"], rank_best=float(r_["rank_best"]), logP=float(r_["logP"]), HA=float(r_["HA"]), MW=float(r_["MW"]),
                             herg_p=r_.get("herg_p", np.nan), pgp_p=r_.get("pgp_p", np.nan), n_flags=r_.get("n_flags", np.nan)))
    des = pd.DataFrame(rows)
    if len(des):
        H, L = des[des["stratum"] == "HIGH"], des[des["stratum"] == "LOW"]
        print(f"  design: {len(pairs)} pairs; balance HIGH / LOW (standardised difference):")
        bal = {}
        for c_ in ("rank_best", "logP", "HA", "MW", "herg_p", "pgp_p"):
            x, y = pd.to_numeric(H[c_], errors="coerce"), pd.to_numeric(L[c_], errors="coerce")
            bal[c_] = dict(high=float(x.mean()), low=float(y.mean()), smd=smd(x, y))
            print(f"    {c_:10s} {bal[c_]['high']:8.2f} / {bal[c_]['low']:8.2f}  SMD {bal[c_]['smd']:+.2f}")
        out["B_balance"] = bal
    # controls
    pool = vt0[(vt0["rank_best"] > 1000) & vt0["eligible"]].copy().reset_index(drop=True)
    pfp = [gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in pool["smi_std"]]
    dfp = [gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in des["smiles"]] if len(des) else []
    sc_l, sc_h = max(pool["logP"].std(), 1e-6), max(pool["HA"].std(), 1e-6)
    ctr, used, chosen_fp = [], set(), []
    targets = []
    for k_, p_ in enumerate(pairs):
        targets.append(("HIGH" if k_ % 2 == 0 else "LOW", p_["hi"] if k_ % 2 == 0 else p_["lo"], k_ + 1))
    for st, tg, k_ in targets[:a.n_controls]:
        dist = np.sqrt(((pool["logP"] - tg["logP"]) / sc_l) ** 2 + ((pool["HA"] - tg["HA"]) / sc_h) ** 2) + rng.uniform(0, 1e-6, len(pool))
        for j in np.argsort(dist.to_numpy()):
            if j in used:
                continue
            if dfp and max(DataStructs.BulkTanimotoSimilarity(pfp[j], dfp)) >= 0.40:
                continue
            if chosen_fp and max(DataStructs.BulkTanimotoSimilarity(pfp[j], chosen_fp)) >= 0.40:
                continue
            used.add(j)
            chosen_fp.append(pfp[j])
            r_ = pool.iloc[j]
            ctr.append(dict(stratum="CONTROL", pair=f"matches_{st}_P{k_:02d}", cluster=-1, smiles=r_["smi_std"], rank_best=float(r_["rank_best"]), logP=float(r_["logP"]), HA=float(r_["HA"]), MW=float(r_["MW"]),
                            herg_p=r_.get("herg_p", np.nan), pgp_p=r_.get("pgp_p", np.nan), n_flags=r_.get("n_flags", np.nan)))
            break
    full = pd.concat([des, pd.DataFrame(ctr)], ignore_index=True)
    full.to_csv(R / "e220_design.csv", index=False)
    print(f"  controls drawn: {len(ctr)} (eligible vendor rows with rank_best > 1000: {len(pool)}); wrote reports\\e220_design.csv")
    if ctr and len(des):
        cdf = pd.DataFrame(ctr)
        print(f"  controls: logP mean {cdf['logP'].mean():.2f}, HA mean {cdf['HA'].mean():.1f}; design: logP mean {des['logP'].mean():.2f}, HA mean {des['HA'].mean():.1f}")
    out["B_controls"] = len(ctr)
    print("  POWER model arm (2 x pairs) versus control arm, one-sided Fisher 0.10")
    nm_, nc_ = 2 * len(pairs), max(len(ctr), 1)
    pw = []
    for pc in (0.01, 0.013, 0.03):
        for pm in (0.05, 0.10, 0.15, 0.25):
            w_ = fpow(nm_, nc_, pm, pc) if nm_ > 0 else float("nan")
            pw.append(dict(p_control=pc, p_model=pm, power=w_))
            print(f"    control {pc:.3f} model {pm:.2f}: power {w_:.3f} (n {nm_} vs {nc_})")
    out["B_power_model_vs_control"] = pw
    npair = len(pairs)
    for pl, ph in ((0.05, 0.25), (0.10, 0.30), (0.10, 0.50)):
        w_ = fpow(npair, npair, ph, pl) if npair else float("nan")
        print(f"    HIGH vs LOW at {npair} per stratum: low {pl:.2f} high {ph:.2f}: power {w_:.3f}")
        out.setdefault("B_power_high_low", []).append(dict(p_low=pl, p_high=ph, power=w_))

    # ---------------- Part C ----------------
    print("\nPART C: temporal split")
    fdates = R / "series_dates.csv"
    if a.skip_dates:
        print("  --skip-dates given: Part C skipped")
        out["C"] = "skipped by --skip-dates"
        d = cnt = elig = None
    else:
        d, cnt, elig = load_labelled(R)
    if not a.skip_dates:
        # dates: the year found in the series name (AMATO2011, BOCK2019_..., WO2023133256 -> 2023); an optional reports\series_dates.csv overrides; series without either are undated and excluded
        import re
        dd = {}
        for s_ in elig:
            m_ = re.search(r"(?:19|20)\d{2}", s_)
            if m_:
                dd[s_] = pd.Timestamp(year=int(m_.group(0)), month=1, day=1)
        if fdates.exists():
            ov = pd.to_datetime(pd.read_csv(fdates, dtype=str).set_index("series")["date"], errors="coerce")
            for s_ in elig:
                if s_ in ov.index and not pd.isna(ov[s_]):
                    dd[s_] = ov[s_]
        dd = pd.Series(dd)
        miss = [s_ for s_ in elig if s_ not in dd.index]
        print("  series dates used (year from the series name" + ("; overridden by reports\\series_dates.csv where given" if fdates.exists() else "") + "): " + ", ".join(f"{s_} {dd[s_].year}" for s_ in elig if s_ in dd.index))
        if miss:
            print(f"  undated series (no year in the name, excluded as test and training series): {miss}")
        elig_d = [s_ for s_ in elig if s_ not in miss]
        lab, ser = d["label"].to_numpy(), d["series"].to_numpy()
        mols = [Chem.MolFromSmiles(s_) for s_ in d["smiles"]]
        logp = np.array([Crippen.MolLogP(m_) for m_ in mols])
        P8 = np.asarray(props(list(d["smiles"])), float)
        RDm = pd.DataFrame([Descriptors.CalcMolDescriptors(m_) for m_ in mols]).replace([np.inf, -np.inf], np.nan)
        okc = [c_ for c_ in RDm.columns if RDm[c_].notna().mean() > 0.99 and RDm[c_].std() > 1e-8]
        RDm = RDm[okc].fillna(RDm[okc].median()).to_numpy(float)
        RDs = np.clip(StandardScaler().fit_transform(RDm), -6, 6)
        ordy = np.array([ORD[x] for x in lab], float)
        w_all = 1.0 / np.sqrt(pd.Series(ser).map(pd.Series(ser).value_counts()).to_numpy())
        tab = {}
        for ts in elig_d:
            earlier = [s_ for s_ in elig_d if dd[s_] < dd[ts]]
            if not earlier:
                continue
            te = np.where(ser == ts)[0]
            hold = set(d["key"].to_numpy()[te])
            tr = np.array([i for i in np.where(np.isin(ser, earlier))[0] if d["key"].iloc[i] not in hold])
            if len(tr) < 30:
                continue
            tg = ser[tr]
            yc = centre(ordy[tr][:, None], tg)[:, 0]
            row = {"LOGP": auc2(logp[te], lab[te], ["A"], ["I"])}
            m1 = Ridge(alpha=1.0).fit(centre(P8[tr], tg), yc, sample_weight=w_all[tr])
            row["PROP8_C"] = auc2(m1.predict(P8[te] - P8[te].mean(axis=0)), lab[te], ["A"], ["I"])
            m2 = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=220).fit(centre(RDs[tr], tg), yc, sample_weight=w_all[tr])
            row["HGB_C"] = auc2(m2.predict(RDs[te] - RDs[te].mean(axis=0)), lab[te], ["A"], ["I"])
            tab[ts] = row
            print(f"  test {ts:26s} (date {dd[ts].date()}, trained on {len(earlier)} earlier series, n {len(tr)}): " + "  ".join(f"{k_} {v_:.3f}" for k_, v_ in row.items()))
        if tab:
            T = pd.DataFrame(tab).T
            res = {}
            for ar in T.columns:
                m_, l_, h_ = boot_mean(T[ar].to_numpy(float), rng, a.n_boot)
                bio = T.loc[[s_ for s_ in T.index if s_.startswith("BIOHAVEN")], ar].mean() if any(s_.startswith("BIOHAVEN") for s_ in T.index) else float("nan")
                non = T.loc[[s_ for s_ in T.index if not s_.startswith("BIOHAVEN")], ar].mean() if any(not s_.startswith("BIOHAVEN") for s_ in T.index) else float("nan")
                res[ar] = dict(mean=m_, lo=l_, hi=h_, biohaven=float(bio), non_biohaven=float(non))
                print(f"  {ar:8s} mean {m_:.3f} [{l_:.3f}, {h_:.3f}] over {len(T)} test series; Biohaven {bio:.3f}; non-Biohaven {non:.3f}")
            bl = max(("PROP8_C", "HGB_C"), key=lambda k_: res[k_]["mean"])
            gain = res[bl]["mean"] - res["LOGP"]["mean"]
            rd = "LEARNED ADDS OVER LOGP" if (gain >= 0.03 and res[bl]["lo"] > 0.55) else "NO GAIN OVER LOGP"
            print(f"READING C (as declared): best learned {bl} - LOGP = {gain:+.3f}; {rd}")
            out["C"] = dict(table=T.to_dict(orient="index"), summary=res, reading=rd, gain=float(gain))
            T.to_csv(R / "e220_temporal.csv")
        else:
            print("  no test series with an earlier dated series")
            out["C"] = "no test series"
    fn_out = "e220_result.json" if isinstance(out.get("C"), dict) else "e220_partial.json"
    (R / fn_out).write_text(json.dumps(out, indent=1, default=str))
    print(f"wrote reports\\{fn_out}" + ("" if fn_out == "e220_result.json" else " (Part C did not run)"))


if __name__ == "__main__":
    main()
