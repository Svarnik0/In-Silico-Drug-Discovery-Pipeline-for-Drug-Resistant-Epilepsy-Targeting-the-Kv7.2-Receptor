#!/usr/bin/env python
"""
E216 (declared in docs/experiment_log.md BEFORE it is run): IS THE SERIES-AGNOSTIC PROPERTY TREND REAL ACROSS COMPANIES AND CHEMOTYPES, and can it rank the vendor shortlist inside its own chemotype clusters? Production models untouched; no gate moves; nothing adopted. Needs reports\\all_extractions_combined.csv (build_all_extractions.py), scripts\\e214_series_trained_biohaven.py (helpers), and for Part 4 reports\\phase3_table_newC2.csv.
Data: all labelled rows of all_extractions_combined.csv with label A / G / I. Series = source, with merges AMATO2011_T1-3 -> AMATO2011, ML213_2011_T1-2 -> ML213_2011, BIOHAVEN_WO2023164538 -> BIOHAVEN_WO2023164536; KNOPP_US9481653 excluded (same measurements as BIOHAVEN_US12351559, E209). Flat-structure dedup (InChIKey first block): a structure occurring in several sources stays in the source with most rows; flat structures with conflicting labels inside a series (stereoisomers) are dropped. EVALUATION SERIES = those with >= 5 A and >= 5 I after cleaning. Labels are those of the extraction files (EC50 <= 10 uM A / > 10 uM I for papers, the Biohaven symbol rule for Biohaven; the patents of other companies without I labels contribute no within-series contrast and no test).
Part 1, LEAVE-ONE-SERIES-OUT: for each evaluation series, train on all OTHER series (compounds that occur in the held-out series removed from training), score the held-out series, metric AUC A vs I inside the series; summary = equal-weight mean over series with a bootstrap over series (5,000). Training uses WITHIN-SERIES CENTRING (properties and ordinal target I=0, G=1, A=2 centred on the series mean; the held-out series is centred on its own mean of properties, which needs no labels), weight 1/sqrt(n) per compound. Arms: PROP8_C (ridge alpha 1 on the 8 properties of the project props(), centred), PROP8_U (the same without centring, E215 style), RD_C (ridge alpha 100 on all RDKit descriptors, standardised, centred), HGB_C (HistGradientBoostingRegressor, depth 3, 200 iterations, learning rate 0.05, min leaf 20, on the centred RDKit descriptors), single fixed-sign properties LOGP (Crippen logP, higher = active), HA (heavy atoms, higher = active), TPSA_NEG (lower TPSA = active), and SIM (mean of the 3 highest Tanimoto similarities to the training A compounds of the other series).
Reading (best of the four learned arms PROP8_C, PROP8_U, RD_C, HGB_C by mean AUC; four arms, so a lead): TRANSFERS ACROSS COMPANIES if mean >= 0.65 AND the series-bootstrap lower bound > 0.55 AND mean exceeds SIM by >= 0.05 AND AUC >= 0.60 on at least 60 % of the NON-Biohaven evaluation series; WEAK if mean 0.58-0.65, or >= 0.65 with any other condition failed; NONE if mean < 0.58. Also reported: the same on Biohaven series only and non-Biohaven only; centred vs uncentred.
Part 2, WHAT CARRIES IT: univariate within-series AUC (A vs I) for each of the 8 properties and Crippen logP in every evaluation series (median over series, number of series with AUC > 0.6 and < 0.4); the pooled centred PROP8 coefficients (standardised) and, per property, the share of series whose own centred coefficient has the same sign as the pooled one (sign agreement).
Part 3, built into Part 1 (richer descriptors RD_C and HGB_C against PROP8_C).
Part 4, VENDOR SHORTLIST WITHIN CHEMOTYPE CLUSTERS (descriptive): the top 200 vendor compounds by rank_best are clustered (Butina, similarity >= 0.40), properties are centred on the cluster mean, and the best centred arm of Part 1 (chosen automatically by mean AUC among PROP8_C, RD_C, HGB_C), trained on all evaluation-eligible series, gives a within-cluster score and rank. Writes reports\\e216_vendor_within_cluster.csv (cluster, size, stage-1 rank_best, within-cluster score and rank; only clusters with >= 3 members are ranked internally). No validation of this ranking exists beyond Part 1.
Predictions (mine, blind): Part 1: PROP8_C mean AUC 0.60-0.70 (WEAK ~50 %, TRANSFERS ~30 %, NONE ~20 %); non-Biohaven series weaker than Biohaven ones (about 0.55-0.62); RD_C and HGB_C not better than PROP8_C (~70 %); centred about equal to uncentred (+/- 0.03); LOGP alone >= 0.60 on about half of the series. Part 2: logP and heavy atoms have the same sign (positive) in at least 70 % of the series; TPSA negative. Part 4: about 30-60 clusters in the top 200 with 3-8 clusters of >= 5 members.
Caveats: label rules and assays differ between sources (A/I from EC50 <= 10 uM versus the symbol bins); a series with 5-10 inactives gives a noisy AUC (the equal-weight mean treats all series alike); series of inactives defined by the authors differ in kind (obvious pharmacophore breaks versus fine SAR), so a property trend can win trivially in some; Part 4 is descriptive.
Refuses to run twice (reports\\e216_result.json) without --force-rescore.
Usage: python scripts\\e216_property_trend_across_series.py --workers 8
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey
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
PROP_NAMES = ["p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"]


def rd_desc(mols):
    rows = []
    for m_ in mols:
        d = Descriptors.CalcMolDescriptors(m_)
        rows.append(d)
    df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    return df


def centre(X, grp):
    X = X.copy()
    for g_ in np.unique(grp):
        ix = grp == g_
        X[ix] = X[ix] - X[ix].mean(axis=0)
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e216_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e216_result.json exists: E216 already ran (--force-rescore needs a logged reason)")
    fn = R / "all_extractions_combined.csv"
    if not fn.exists():
        raise SystemExit("reports\\all_extractions_combined.csv not found (python scripts\\build_all_extractions.py)")
    raw = pd.read_csv(fn, dtype=str, keep_default_na=False)
    raw = raw[raw["label"].isin(ORD) & (raw["source"] != "KNOPP_US9481653")]
    raw["series"] = raw["source"].map(lambda s_: MERGE.get(s_, s_))
    recs = []
    for ser, lab, s_ in zip(raw["series"], raw["label"], raw["smiles"]):
        m_ = standardize(s_)
        if m_ is not None:
            recs.append((ser, lab, Chem.MolToSmiles(m_), MolToInchiKey(m_)[:14]))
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
    print(f"labelled compounds {len(d)} in {d['series'].nunique()} series; conflicting flat structures dropped {len(conf)}; evaluation series ({len(elig)}): " + ", ".join(f"{s_} {cnt.loc[s_, 'A']}A/{cnt.loc[s_, 'G']}G/{cnt.loc[s_, 'I']}I" for s_ in elig), flush=True)
    smis = list(d["smiles"])
    lab = d["label"].to_numpy()
    ser = d["series"].to_numpy()
    keys = d["key"].to_numpy()
    ordy = np.array([ORD[x] for x in lab], float)
    mols = [Chem.MolFromSmiles(s_) for s_ in smis]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m_) for m_ in mols]
    P8 = np.asarray(props(smis), float)
    logp = np.array([Crippen.MolLogP(m_) for m_ in mols])
    ha = np.array([m_.GetNumHeavyAtoms() for m_ in mols], float)
    tpsa = np.array([rdMolDescriptors.CalcTPSA(m_) for m_ in mols])
    RD = rd_desc(mols)
    ok_cols = [c_ for c_ in RD.columns if RD[c_].notna().mean() > 0.99 and RD[c_].std() > 1e-8]
    RD = RD[ok_cols].fillna(RD[ok_cols].median()).to_numpy(float)
    RDs = StandardScaler().fit_transform(RD)
    RDs = np.clip(RDs, -6, 6)
    print(f"properties: 8 project properties, {RDs.shape[1]} RDKit descriptors", flush=True)
    w_all = 1.0 / np.sqrt(pd.Series(ser).map(pd.Series(ser).value_counts()).to_numpy())

    def train_pred(train_idx, test_idx, test_X_c, arm):
        """train on train_idx (series-centred), predict test_X (already centred or not depending on arm)"""
        tr = train_idx
        tg = ser[tr]
        yc = ordy[tr].copy()
        if arm.endswith("_C"):
            yc = centre(yc[:, None], tg)[:, 0]
        w = w_all[tr]
        if arm == "PROP8_C":
            X = centre(P8[tr], tg)
            return Ridge(alpha=1.0).fit(X, yc, sample_weight=w).predict(test_X_c["P8"])
        if arm == "PROP8_U":
            return Ridge(alpha=1.0).fit(StandardScaler().fit(P8[tr]).transform(P8[tr]), ordy[tr], sample_weight=w).predict(StandardScaler().fit(P8[tr]).transform(test_X_c["P8u"]))
        if arm == "RD_C":
            return Ridge(alpha=100.0).fit(centre(RDs[tr], tg), yc, sample_weight=w).predict(test_X_c["RD"])
        if arm == "HGB_C":
            return HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=216).fit(centre(RDs[tr], tg), yc, sample_weight=w).predict(test_X_c["RD"])
        raise ValueError(arm)

    arms = ["PROP8_C", "PROP8_U", "RD_C", "HGB_C"]
    base = ["LOGP", "HA", "TPSA_NEG", "SIM"]
    auc_tab = {}
    for hs in elig:
        te = np.where(ser == hs)[0]
        hold_keys = set(keys[te])
        tr = np.array([i for i in np.where(ser != hs)[0] if keys[i] not in hold_keys and ser[i] in set(cnt.index[(cnt["A"] >= 1) & (cnt["I"] >= 1)])])
        tx = {"P8": P8[te] - P8[te].mean(axis=0), "P8u": P8[te], "RD": RDs[te] - RDs[te].mean(axis=0)}
        row = {}
        for ar in arms:
            s_ = train_pred(tr, te, tx, ar)
            row[ar] = auc2(s_, lab[te], ["A"], ["I"])
        row["LOGP"] = auc2(logp[te], lab[te], ["A"], ["I"])
        row["HA"] = auc2(ha[te], lab[te], ["A"], ["I"])
        row["TPSA_NEG"] = auc2(-tpsa[te], lab[te], ["A"], ["I"])
        trA = [i for i in tr if lab[i] == "A"]
        fa = [fps[i] for i in trA]
        sim = np.array([np.sort(DataStructs.BulkTanimotoSimilarity(fps[i], fa))[-3:].mean() for i in te])
        row["SIM"] = auc2(sim, lab[te], ["A"], ["I"])
        auc_tab[hs] = row
    tab = pd.DataFrame(auc_tab).T[arms + base]
    pd.set_option("display.width", 200)
    print("\nPart 1: leave-one-series-out, AUC A vs I inside the held-out series")
    print(tab.round(3).to_string())
    rng = np.random.default_rng(216)
    bio = [s_ for s_ in elig if s_.startswith("BIOHAVEN")]
    nonbio = [s_ for s_ in elig if not s_.startswith("BIOHAVEN")]
    summ = {}
    for ar in arms + base:
        v = tab[ar].to_numpy(float)
        bs = [np.nanmean(rng.choice(v, len(v))) for _ in range(a.n_boot)]
        summ[ar] = dict(mean=float(np.nanmean(v)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                        bio=float(np.nanmean(tab.loc[bio, ar])) if bio else float("nan"), nonbio=float(np.nanmean(tab.loc[nonbio, ar])) if nonbio else float("nan"),
                        share_ge60_nonbio=float((tab.loc[nonbio, ar] >= 0.60).mean()) if nonbio else float("nan"))
        s_ = summ[ar]
        print(f"{ar:9s} mean {s_['mean']:.3f} [{s_['lo']:.3f}, {s_['hi']:.3f}]  Biohaven {s_['bio']:.3f}  non-Biohaven {s_['nonbio']:.3f}  share >= 0.60 non-Biohaven {s_['share_ge60_nonbio']:.2f}")
    best = max(arms, key=lambda x: summ[x]["mean"])
    sb = summ[best]
    conds = [sb["mean"] >= 0.65, sb["lo"] > 0.55, sb["mean"] - summ["SIM"]["mean"] >= 0.05, sb["share_ge60_nonbio"] >= 0.60]
    if all(conds):
        rd = "TRANSFERS ACROSS COMPANIES"
    elif sb["mean"] >= 0.58:
        rd = "WEAK"
    else:
        rd = "NONE"
    reading = f"best learned arm {best}: mean {sb['mean']:.3f} [{sb['lo']:.3f}, {sb['hi']:.3f}], SIM {summ['SIM']['mean']:.3f}, non-Biohaven share >= 0.60 {sb['share_ge60_nonbio']:.2f}, conditions {conds} -> {rd}"
    print("READING 1 (as declared): " + reading)

    # ---------------- Part 2 ----------------
    pn = ["MW-like/heavy", "logP", "TPSA", "HBD", "HBA", "rotb", "arom", "p8"]
    uni = {}
    for j in range(P8.shape[1]):
        v = [auc2(P8[ser == s_, j], lab[ser == s_], ["A"], ["I"]) for s_ in elig]
        uni[f"P8_{j}"] = dict(median=float(np.nanmedian(v)), gt60=int(np.sum(np.array(v) > 0.6)), lt40=int(np.sum(np.array(v) < 0.4)))
    v = [auc2(logp[ser == s_], lab[ser == s_], ["A"], ["I"]) for s_ in elig]
    uni["Crippen_logP"] = dict(median=float(np.nanmedian(v)), gt60=int(np.sum(np.array(v) > 0.6)), lt40=int(np.sum(np.array(v) < 0.4)))
    print("\nPart 2: univariate within-series AUC (median over series; series > 0.6; series < 0.4)")
    for k_, v_ in uni.items():
        print(f"  {k_:13s} median {v_['median']:.3f}  >0.6 in {v_['gt60']}  <0.4 in {v_['lt40']}")
    use = np.isin(ser, [s_ for s_ in cnt.index if cnt.loc[s_, "A"] >= 1 and cnt.loc[s_, "I"] >= 1])
    sc8 = StandardScaler().fit(centre(P8[use], ser[use]))
    Xc = sc8.transform(centre(P8[use], ser[use]))
    yc = centre(ordy[use][:, None], ser[use])[:, 0]
    pooled = Ridge(alpha=1.0).fit(Xc, yc, sample_weight=w_all[use]).coef_
    agree = []
    for j in range(P8.shape[1]):
        sg = []
        for s_ in elig:
            ix = ser[use] == s_
            if ix.sum() < 10:
                continue
            c_ = np.corrcoef(Xc[ix, j], yc[ix])[0, 1]
            sg.append(np.sign(c_) == np.sign(pooled[j]))
        agree.append(float(np.mean(sg)) if sg else float("nan"))
    print("pooled centred PROP8 coefficients (standardised) and the share of evaluation series with the same sign:")
    for j in range(P8.shape[1]):
        print(f"  property {j}: {pooled[j]:+.3f}   sign agreement {agree[j]:.2f}")
    print("  (property order as in scripts\\gc_v2_decoys.props)")

    # ---------------- Part 4 ----------------
    out = dict(n=len(d), series=len(elig), eligible=elig, part1=summ, per_series=tab.to_dict(orient="index"), reading=reading, uni=uni, coef=[float(x) for x in pooled], sign_agreement=agree)
    fnv = R / "phase3_table_newC2.csv"
    if fnv.exists():
        vt = pd.read_csv(fnv)
        vt = vt.nsmallest(200, "rank_best").reset_index(drop=True)
        vs, keep = [], []
        for i_, s_ in enumerate(vt["smiles"]):
            m_ = standardize(s_) if isinstance(s_, str) else None
            if m_ is not None:
                vs.append(Chem.MolToSmiles(m_))
                keep.append(i_)
        vt = vt.iloc[keep].reset_index(drop=True)
        vm = [Chem.MolFromSmiles(s_) for s_ in vs]
        vf = [gen.GetFingerprint(m_) for m_ in vm]
        cl = butina_sim(vf, 0.40)
        P8v = np.asarray(props(vs), float)
        RDv = rd_desc(vm)
        RDv = RDv.reindex(columns=ok_cols)
        RDv = RDv.fillna(pd.DataFrame(RD, columns=ok_cols).median()).to_numpy(float)
        scl = StandardScaler().fit(RD)
        RDvs = np.clip(scl.transform(RDv), -6, 6)
        centr = [x for x in ("PROP8_C", "RD_C", "HGB_C")]
        bestc = max(centr, key=lambda x: summ[x]["mean"])
        trall = np.where(use)[0]
        score = np.zeros(len(vt))
        for c_ in np.unique(cl):
            ix = np.where(cl == c_)[0]
            tx = {"P8": P8v[ix] - P8v[ix].mean(axis=0), "RD": RDvs[ix] - RDvs[ix].mean(axis=0)}
            score[ix] = train_pred(trall, ix, tx, bestc)
        vt["cluster"] = cl
        vt["cluster_size"] = pd.Series(cl).map(pd.Series(cl).value_counts()).to_numpy()
        vt["within_cluster_score"] = score
        vt["within_cluster_rank"] = vt.groupby("cluster")["within_cluster_score"].rank(ascending=False, method="first")
        vt.loc[vt["cluster_size"] < 3, ["within_cluster_score", "within_cluster_rank"]] = np.nan
        vt["arm"] = bestc
        vt.to_csv(R / "e216_vendor_within_cluster.csv", index=False)
        sizes = pd.Series(cl).value_counts()
        out["part4"] = dict(arm=bestc, clusters=int(len(sizes)), ge3=int((sizes >= 3).sum()), ge5=int((sizes >= 5).sum()))
        print(f"\nPart 4: top 200 vendor compounds by rank_best in {len(sizes)} Butina clusters (similarity >= 0.40); clusters with >= 3 members {int((sizes >= 3).sum())}, with >= 5 members {int((sizes >= 5).sum())}; arm {bestc}; wrote reports\\e216_vendor_within_cluster.csv")
    else:
        print("\nPart 4 skipped: reports\\phase3_table_newC2.csv not found")
    tab.to_csv(R / "e216_loso.csv")
    (R / "e216_result.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote reports\\e216_loso.csv, e216_result.json")


if __name__ == "__main__":
    main()
