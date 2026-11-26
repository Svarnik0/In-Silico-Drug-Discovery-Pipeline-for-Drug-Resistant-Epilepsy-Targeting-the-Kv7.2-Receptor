#!/usr/bin/env python
"""
E215 (declared in docs/experiment_log.md BEFORE it is run): COMPUTATIONAL PROGRAMME FOR WITHIN-SERIES RANKING after E213/E214 (no CRO data assumed). Production models untouched; no gate moves; nothing is adopted. Uses the E214 data, cleaning and code (scripts\\e214_series_trained_biohaven.py must be in the same folder).
Part A, LEARNING CURVE: on E201 alone (cluster-held-out folds G35, 5 folds x 3 repeats), train on n = 10, 20, 40, 80, 160, 320 and all labelled members drawn from the training folds (5 draws per fold, at least 3 per label where available); arms PROP, SIM, RIDGE_ORD, PROPSTRUCT; metric AUC A vs I on the held-out fold, pooled. Reading: DATA NEED = the smallest n at which PROPSTRUCT's median AUC reaches 0.70 and stays >= 0.70 for larger n; and the n at which it first exceeds PROP by 0.05.
Part B, STACKING: on E201 compounds that have an E213 score (reports\\e213_scores.csv: v1 production W raw logit, C raw score; the v1 models never saw E201): PROPSTRUCT versus PROPSTRUCT + W, + C, + W + C added as standardised columns to the property stage (G35 folds, 5 x 3, A vs I). Reading: a score ADDS if the AUC gain >= +0.02 and the lower bound of a bootstrap over G60 clusters of the paired difference > 0; otherwise REDUNDANT.
Part C, CROSS-SERIES TRANSFER: leave-one-set-out over E187, E192, E201, E208 (E202 merged into the training side only): train on the other three sets, test within the held-out set; arms SIM, PROP, RIDGE_ORD, PROPSTRUCT, SVR_ORD. Metric: AUC A vs I within the held-out set (and Spearman with A>G>I). Reading: STRUCTURE TRANSFERS if PROPSTRUCT >= 0.65 on at least 3 of 4 held-out sets AND its mean exceeds the mean of PROP by >= 0.03; PROPERTY TREND ONLY if PROP (or PROPSTRUCT) >= 0.65 on at least 3 of 4 but the mean gain over PROP < 0.03; otherwise NO TRANSFER.
Part D, COVERAGE and LOCAL SCORES FOR THE VENDOR TABLE (descriptive): for reports\\phase3_table_newC2.csv, the maximum Tanimoto similarity of every vendor compound to the labelled Biohaven compounds (all five sets, cleaned) and the nearest set; counts and shares of the top 50 / 100 / 200 by rank_W, rank_C and rank_best with similarity >= 0.50 / 0.60 / 0.70; the PROPSTRUCT and RIDGE_ORD models trained on all cleaned compounds score every vendor compound and the file flags IN-DOMAIN those with similarity >= 0.50 to a labelled compound (local score meaningful only there). Writes reports\\e215_vendor_local_scores.csv.
Predictions (mine; E214 numbers already seen, so A is not blind): A: PROPSTRUCT crosses 0.70 at n about 40-80 and exceeds PROP by 0.05 at n about 80-160; B: REDUNDANT for W and C (E213: W has no within-series signal, ~85 %); C: PROPERTY TREND ONLY (~50 %), NO TRANSFER (~35 %), STRUCTURE TRANSFERS (~15 %); D: fewer than 25 % of the top 100 vendor compounds by rank_best have similarity >= 0.50 to any labelled Biohaven compound (the vendor table was built from other chemistry; I have not looked).
Caveats: coarse symbol labels; one company; Part C asks whether what is learned in some Biohaven series ranks another Biohaven series (different scaffolds, same assay and label rule); Part D is coverage, not validation.
Refuses to run twice (reports\\e215_result.json) without --force-rescore.
Usage: python scripts\\e215_series_program.py --workers 8
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from e214_series_trained_biohaven import ORD, SETS, auc2, butina_sim, fit_predict, folds_group, tani_kernel

RDLogger.DisableLog("rdApp.*")


def load_clean(R, P):
    rows, seen = [], {}
    for nm, fn in SETS:
        p = next((d / fn for d in (R, P, R.parent / "data", R.parent) if (d / fn).exists()), None)
        if p is None:
            raise SystemExit(f"{fn} not found in reports\\ or processed\\")
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        for lab, s_ in zip(df["label"], df["smiles"]):
            m_ = standardize(s_)
            if m_ is None or lab not in ORD:
                continue
            k_ = MolToInchiKey(m_)[:14]
            if k_ in seen:
                seen[k_][1].add(lab)
                continue
            seen[k_] = (len(rows), {lab})
            rows.append((nm, Chem.MolToSmiles(m_), lab, k_))
    conf = {k_ for k_, (i_, ls_) in seen.items() if len(ls_) > 1}
    return pd.DataFrame([r_[:3] for r_ in rows if r_[3] not in conf], columns=["set", "smiles", "label"]), len(conf)


def light(tr, te, C, B, Pz, ordy):
    ya = ordy[tr]
    out = {}
    Kte = tani_kernel(B[te], B[tr[ya == 2]]) if (ya == 2).any() else np.zeros((len(te), 1))
    out["SIM"] = np.sort(Kte, axis=1)[:, -3:].mean(axis=1)
    pm = Ridge(alpha=1.0).fit(Pz[tr], ya)
    out["PROP"] = pm.predict(Pz[te])
    out["RIDGE_ORD"] = Ridge(alpha=10.0).fit(C[tr], ya).predict(C[te])
    out["PROPSTRUCT"] = pm.predict(Pz[te]) + Ridge(alpha=10.0).fit(C[tr], ya - pm.predict(Pz[tr])).predict(C[te])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    if (R / "e215_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e215_result.json exists: E215 already ran (--force-rescore needs a logged reason)")
    d0, nconf = load_clean(R, P)
    smis = list(d0["smiles"])
    lab = d0["label"].to_numpy()
    sets_arr = d0["set"].to_numpy()
    ordy = np.array([ORD[x] for x in lab])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [Chem.MolFromSmiles(s_) for s_ in smis]
    fps = [gen.GetFingerprint(m_) for m_ in mols]
    B = np.array([list(f_) for f_ in fps], dtype=np.float32)
    C = np.log1p(np.array([gen.GetCountFingerprintAsNumPy(m_) for m_ in mols], dtype=np.float32))
    pscal = StandardScaler().fit(props(smis))
    Pz = pscal.transform(props(smis))
    g35 = butina_sim(fps, 0.65)
    g60 = butina_sim(fps, 0.40)
    print(f"kept {len(d0)} compounds (conflicting flat structures dropped: {nconf}); per set {d0['set'].value_counts().to_dict()}", flush=True)
    res = dict(n=len(d0), dropped_conflicts=nconf)
    rng = np.random.default_rng(215)

    # ---------------- Part A: learning curve on E201 ----------------
    e201 = np.where(sets_arr == "E201")[0]
    sizes = [10, 20, 40, 80, 160, 320, 10 ** 6]
    curve = {n_: {ar: [] for ar in ("PROP", "SIM", "RIDGE_ORD", "PROPSTRUCT")} for n_ in sizes}
    for rep in range(3):
        fold = folds_group(g35[e201], ordy[e201], 215 + rep)
        for k in range(5):
            te = e201[fold == k]
            trall = e201[fold != k]
            for n_ in sizes:
                if n_ >= len(trall):
                    draws = [trall]
                else:
                    draws = []
                    for _ in range(5):
                        pick = []
                        for cl in (0, 1, 2):
                            ix = trall[ordy[trall] == cl]
                            q = max(min(3, len(ix)), int(round(n_ * len(ix) / len(trall))))
                            pick += list(rng.choice(ix, min(q, len(ix)), replace=False))
                        draws.append(np.array(pick))
                for tr in draws:
                    if (ordy[tr] == 2).sum() < 2:
                        continue
                    o = light(tr, te, C, B, Pz, ordy)
                    v = {ar: auc2(o[ar], lab[te], ["A"], ["I"]) for ar in o}
                    for ar in o:
                        if np.isfinite(v[ar]):
                            curve[n_][ar].append(v[ar])
    print("\nPart A: learning curve on E201 (AUC A vs I on cluster-held-out folds; median over folds, repeats and draws)")
    print(f"{'n':>8s} " + " ".join(f"{ar:>11s}" for ar in curve[sizes[0]]))
    res["A"] = {}
    for n_ in sizes:
        meds = {ar: float(np.median(v_)) if v_ else float("nan") for ar, v_ in curve[n_].items()}
        res["A"][str(n_ if n_ < 10 ** 6 else "all")] = meds
        print(f"{(str(n_) if n_ < 10 ** 6 else 'all'):>8s} " + " ".join(f"{meds[ar]:11.3f}" for ar in meds))
    keys = [str(n_ if n_ < 10 ** 6 else "all") for n_ in sizes]
    ps = [res["A"][k_]["PROPSTRUCT"] for k_ in keys]
    pp = [res["A"][k_]["PROP"] for k_ in keys]
    need70 = next((keys[i] for i in range(len(keys)) if all(x >= 0.70 for x in ps[i:])), "not reached")
    need_gain = next((keys[i] for i in range(len(keys)) if ps[i] - pp[i] >= 0.05), "not reached")
    res["A_reading"] = dict(n_for_070=need70, n_for_gain_005_over_PROP=need_gain)
    print(f"READING A (as declared): PROPSTRUCT stays >= 0.70 from n = {need70}; exceeds PROP by 0.05 from n = {need_gain}")

    # ---------------- Part B: stacking with the v1 production scores on E201 ----------------
    fn13 = R / "e213_scores.csv"
    if fn13.exists():
        s13 = pd.read_csv(fn13)
        s13["smiles"] = [Chem.MolToSmiles(m_) if (m_ := standardize(s_)) is not None else s_ for s_ in s13["smiles"]]
        s13 = s13.drop_duplicates("smiles").set_index("smiles")
        idx = np.array([i for i in e201 if smis[i] in s13.index])
        if len(idx) < 100:
            raise SystemExit(f"only {len(idx)} E201 compounds match reports\\e213_scores.csv: stop and report")
        W = StandardScaler().fit_transform(s13.loc[[smis[i] for i in idx], ["W_raw"]].to_numpy())
        Cs = StandardScaler().fit_transform(s13.loc[[smis[i] for i in idx], ["C_raw"]].to_numpy())
        sub = {"PS": Pz[idx], "PS+W": np.c_[Pz[idx], W], "PS+C": np.c_[Pz[idx], Cs], "PS+W+C": np.c_[Pz[idx], W, Cs]}
        oofb = {k_: np.zeros((3, len(idx))) for k_ in sub}
        gsub = g35[idx]
        for rep in range(3):
            fold = folds_group(gsub, ordy[idx], 215 + rep)
            for k in range(5):
                te, tr = np.where(fold == k)[0], np.where(fold != k)[0]
                for nm_, Xp in sub.items():
                    pm = Ridge(alpha=1.0).fit(Xp[tr], ordy[idx][tr])
                    rs = ordy[idx][tr] - pm.predict(Xp[tr])
                    oofb[nm_][rep, te] = pm.predict(Xp[te]) + Ridge(alpha=10.0).fit(C[idx][tr], rs).predict(C[idx][te])
        labi = lab[idx]
        mean_b = {k_: oofb[k_].mean(axis=0) for k_ in sub}
        ug = np.unique(g60[idx])
        byg = {g_: np.where(g60[idx] == g_)[0] for g_ in ug}
        res["B"] = {"n": int(len(idx))}
        print(f"\nPart B: stacking on E201 ({len(idx)} compounds with an E213 score), AUC A vs I, G35 folds")
        base_auc = auc2(mean_b["PS"], labi, ["A"], ["I"])
        print(f"  PROPSTRUCT {base_auc:.3f}")
        for k_ in ("PS+W", "PS+C", "PS+W+C"):
            d_ = auc2(mean_b[k_], labi, ["A"], ["I"]) - base_auc
            bs = []
            for _ in range(a.n_boot):
                ix = np.concatenate([byg[g_] for g_ in rng.choice(ug, len(ug))])
                x1, x2 = auc2(mean_b[k_], labi, ["A"], ["I"], ix), auc2(mean_b["PS"], labi, ["A"], ["I"], ix)
                if np.isfinite(x1) and np.isfinite(x2):
                    bs.append(x1 - x2)
            lo = float(np.percentile(bs, 2.5)) if len(bs) > 50 else float("nan")
            hi = float(np.percentile(bs, 97.5)) if len(bs) > 50 else float("nan")
            verdict = "ADDS" if d_ >= 0.02 and lo > 0 else "REDUNDANT"
            res["B"][k_] = dict(auc=float(base_auc + d_), diff=float(d_), lo=lo, hi=hi, verdict=verdict)
            print(f"  {k_:7s} {base_auc + d_:.3f}  diff {d_:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {verdict}")
    else:
        print("\nPart B skipped: reports\\e213_scores.csv not found")

    # ---------------- Part C: leave-one-set-out ----------------
    print("\nPart C: cross-series transfer (train on the other sets, AUC A vs I inside the held-out set)")
    res["C"] = {}
    arms_c = ["SIM", "PROP", "RIDGE_ORD", "PROPSTRUCT", "SVR_ORD"]
    print(f"{'held-out':9s} {'n A/I':>9s} " + " ".join(f"{ar:>11s}" for ar in arms_c))
    for hs in ("E187", "E192", "E201", "E208"):
        te = np.where(sets_arr == hs)[0]
        tr = np.where(sets_arr != hs)[0]
        o = fit_predict(tr, te, C, B, Pz, ordy, a.workers, 215)
        vals = {ar: auc2(o[ar], lab[te], ["A"], ["I"]) for ar in arms_c}
        sp_ = {ar: float(spearmanr(o[ar], ordy[te])[0]) for ar in arms_c}
        res["C"][hs] = dict(auc=vals, spearman=sp_, nA=int((lab[te] == "A").sum()), nI=int((lab[te] == "I").sum()))
        print(f"{hs:9s} {res['C'][hs]['nA']:>4d}/{res['C'][hs]['nI']:<4d} " + " ".join(f"{vals[ar]:11.3f}" for ar in arms_c))
    mean_c = {ar: float(np.nanmean([res["C"][h]["auc"][ar] for h in res["C"]])) for ar in arms_c}
    n65_ps = sum(res["C"][h]["auc"]["PROPSTRUCT"] >= 0.65 for h in res["C"])
    n65_pr = sum(max(res["C"][h]["auc"]["PROP"], res["C"][h]["auc"]["PROPSTRUCT"]) >= 0.65 for h in res["C"])
    if n65_ps >= 3 and mean_c["PROPSTRUCT"] - mean_c["PROP"] >= 0.03:
        rc = "STRUCTURE TRANSFERS"
    elif n65_pr >= 3:
        rc = "PROPERTY TREND ONLY"
    else:
        rc = "NO TRANSFER"
    res["C_mean"] = mean_c
    res["C_reading"] = rc
    print("means: " + ", ".join(f"{ar} {v:.3f}" for ar, v in mean_c.items()))
    print(f"READING C (as declared): {rc} (PROPSTRUCT >= 0.65 on {n65_ps} of 4 sets)")

    # ---------------- Part D: vendor coverage and local scores ----------------
    fnv = R / "phase3_table_newC2.csv"
    if fnv.exists():
        vt = pd.read_csv(fnv)
        vs, keep = [], []
        for i_, s_ in enumerate(vt["smiles"]):
            m_ = standardize(s_) if isinstance(s_, str) else None
            if m_ is not None:
                vs.append(Chem.MolToSmiles(m_))
                keep.append(i_)
        vt = vt.iloc[keep].reset_index(drop=True)
        vm = [Chem.MolFromSmiles(s_) for s_ in vs]
        vf = [gen.GetFingerprint(m_) for m_ in vm]
        simmat = np.array([DataStructs.BulkTanimotoSimilarity(f_, fps) for f_ in vf])
        vt["maxsim_labelled"] = simmat.max(axis=1)
        vt["nearest_set"] = sets_arr[simmat.argmax(axis=1)]
        vt["nearest_label"] = lab[simmat.argmax(axis=1)]
        res["D"] = {}
        print(f"\nPart D: vendor table ({len(vt)} compounds): similarity to the {len(d0)} labelled Biohaven compounds")
        for rk in ("rank_W", "rank_C", "rank_best"):
            if rk not in vt.columns:
                continue
            for top in (50, 100, 200):
                sel = vt.nsmallest(top, rk)
                sh = {th: float((sel["maxsim_labelled"] >= th).mean()) for th in (0.50, 0.60, 0.70)}
                res["D"][f"{rk}_top{top}"] = sh
                print(f"  {rk:9s} top {top:3d}: >=0.50 {sh[0.50]:.2f}  >=0.60 {sh[0.60]:.2f}  >=0.70 {sh[0.70]:.2f}")
        print(f"  whole table: >=0.50 {float((vt['maxsim_labelled'] >= 0.50).mean()):.3f}  (n {int((vt['maxsim_labelled'] >= 0.50).sum())})")
        Cv = np.log1p(np.array([gen.GetCountFingerprintAsNumPy(m_) for m_ in vm], dtype=np.float32))
        Pv = pscal.transform(props(vs))
        pm = Ridge(alpha=1.0).fit(Pz, ordy)
        vt["local_PROPSTRUCT"] = pm.predict(Pv) + Ridge(alpha=10.0).fit(C, ordy - pm.predict(Pz)).predict(Cv)
        vt["local_RIDGE_ORD"] = Ridge(alpha=10.0).fit(C, ordy).predict(Cv)
        vt["IN_DOMAIN"] = vt["maxsim_labelled"] >= 0.50
        vt.to_csv(R / "e215_vendor_local_scores.csv", index=False)
        print("  wrote reports\\e215_vendor_local_scores.csv (local scores meaningful only where IN_DOMAIN)")
    else:
        print("\nPart D skipped: reports\\phase3_table_newC2.csv not found")
    (R / "e215_result.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote reports\\e215_result.json")


if __name__ == "__main__":
    main()
