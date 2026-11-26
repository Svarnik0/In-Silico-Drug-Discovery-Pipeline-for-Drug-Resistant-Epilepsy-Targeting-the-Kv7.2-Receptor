#!/usr/bin/env python
"""
E143 (declared in docs/experiment_log.md BEFORE it is run): library-style routing between BAG8 and GF. E139 showed that on the screen's own library (E78 P+R) BAG8 and GF are similar and the blend is a little better than BAG8, while on literature chemotypes (Icagen) GF alone is far better (top-decile hit rate 0.714 vs 0.233; blend 0.524). Idea: use BAG8 (or the blend) for screening-library compounds and GF for med-chem chemotypes, decided by a style detector. Evaluation only; BAG8 and GF are not changed.
DESIGN DECISION (important): routing is done per SET (library), not per compound. A per-compound weight from a style detector would leak: med-chem positives look med-chem-like and MLSMR decoys do not (E63b: probe AUC 0.84-0.99 against MLSMR decoys), so the detector itself would separate positives from decoys and inflate any score that contains it. A set-level switch applies one scorer to every compound of a set, so no style information can enter the positive-versus-decoy contrast.
Style detector: logistic regression (C 0.1, balanced) on log1p Morgan-2 counts (2048), MEDCHEM pool (data\\processed\\e63_medchem_pool.csv, up to 15,000 compounds, standardised) vs MLSMR pool (the 28,965-compound decoy pool of E105, up to 15,000 compounds); 5-fold cross-fit AUC reported; the final detector is fitted on all training compounds. Set style = median detector probability over the set's POSITIVES (for E78: the clean P rows).
Sets: E78 clean P vs R (structure-key-clean rows as E138; metric AUC P vs R), Icagen (80 positives, 8 series) and every Angelini file in chembl_variant_eval.FILES with >= 5 compounds (cluster-weighted AUC against property-matched decoys, 50 per positive, E62/E105 protocol; Angelini is DESCRIPTIVE ONLY as in E105: both BAG8 and EN_GF uses are spent and nothing here is a confirmation). Per set: performance of BAG8, GF, CONS = (z(BAG8)+z(GF))/2 (z over the decoy pool).
Rule (fixed now): choose GF if the set style >= 0.5, else BAG8.
Gates: G0a cross-fit AUC of the detector >= 0.90. G0b the median style of E78 P is < 0.5 and that of Icagen positives is >= 0.5. G1 over the evaluated sets (needs >= 5, else CANNOT BE RESOLVED): mean performance of the rule exceeds that of always-BAG8 by >= 0.02 AND that of always-CONS by >= 0.02, and the rule is within 0.01 of the best fixed choice (always-BAG8, always-GF, always-CONS). Bootstrap over sets (5,000) is printed for the three differences but with this few sets it is descriptive. Reading: ROUTING SUPPORTED (development look) if G0a, G0b and G1; DETECTOR ONLY if G0a and G0b but not G1; NOT SHOWN otherwise.
Adoption: nothing is adopted from this run. Every set used here has been looked at (Icagen selected GF in E69/E103; Angelini spent), so a pass is a development result. The confirmatory set is the E116 ChEMBL positives, which would need GF scores added (separate declaration).
Predictions: G0a ~85 %; G0b ~70 % (positives of Icagen and Angelini are patent/med-chem chemotypes, the E78 P actives are library compounds); G1 ~30 % (few sets, Angelini behaviour of GF versus BAG8 unknown to me); ROUTING SUPPORTED ~20 %, DETECTOR ONLY ~50 %, NOT SHOWN ~30 %.
Usage: python scripts\\e143_style_routing.py [--workers 8] [--per-pos 50] [--n-boot 5000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 2026
N_TRAIN = 15000
KEYS = ("BAG8", "GF", "CONS")


def rule_eval(perf, style, thr=0.5):
    """perf: {set: {scorer: value}}, style: {set: median p}; returns mean performance of the rule and of each fixed choice"""
    sets = list(perf)
    rule = [perf[s]["GF"] if style[s] >= thr else perf[s]["BAG8"] for s in sets]
    out = {"RULE": float(np.mean(rule))}
    for k in KEYS:
        out["always_" + k] = float(np.mean([perf[s][k] for s in sets]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    from analog_ranking_suite import build_scorer, counts_fp
    from chembl_variant_eval import FILES, build_decoys, load_smiles
    from chem_utils import standardize
    from common import DIRS, ensure_directories
    from company_eval import butina, share
    from e133_overlap_audit import key14
    from gc_v2_decoys import props
    from gf_followup_eval import GF
    from icagen_eval import PASSED, col, cw_mean
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    scorer, _ = build_scorer(R, P_, a.workers, False)
    gf = GF(R, a.workers)
    sp = pd.read_csv(P_ / "hts_split.csv")
    pool = []
    for s in pd.read_csv(P_ / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm = props(pool)
    print(f"decoy pool {len(pool)}: scoring ...")
    S_pool, g_pool = scorer(pool), gf(pool)
    mu = {"BAG8": S_pool["BAG8"].mean(), "GF": np.nanmean(g_pool)}
    sd = {"BAG8": S_pool["BAG8"].std() + 1e-9, "GF": np.nanstd(g_pool) + 1e-9}

    def models(S, g):
        zb, zg = (S["BAG8"] - mu["BAG8"]) / sd["BAG8"], (g - mu["GF"]) / sd["GF"]
        return {"BAG8": np.asarray(S["BAG8"], float), "GF": np.asarray(g, float), "CONS": (zb + zg) / 2}

    M_pool = models(S_pool, g_pool)

    # ---------------- style detector
    mc = pd.read_csv(P_ / "e63_medchem_pool.csv")
    mc_smi = []
    for s in mc["smiles"].dropna().unique():
        m_ = standardize(s)
        if m_ is not None:
            mc_smi.append(Chem.MolToSmiles(m_))
    mc_smi = list(dict.fromkeys(mc_smi))
    sub = lambda v: [v[i] for i in rng.permutation(len(v))[:N_TRAIN]]
    tr_mc, tr_ml = sub(mc_smi), sub(pool)
    Xd = np.log1p(counts_fp(tr_mc + tr_ml))
    yd = np.r_[np.ones(len(tr_mc)), np.zeros(len(tr_ml))]
    oof = np.zeros(len(yd))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, yd):
        oof[te] = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xd[tr], yd[tr]).predict_proba(Xd[te])[:, 1]
    auc_d = roc_auc_score(yd, oof)
    det = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xd, yd)
    style = lambda smis: det.predict_proba(np.log1p(counts_fp(list(smis))))[:, 1]
    print(f"style detector: MEDCHEM {len(tr_mc)} vs MLSMR {len(tr_ml)}; 5-fold cross-fit AUC {auc_d:.3f}")
    g0a = auc_d >= 0.90

    perf, sty = {}, {}
    # ---------------- E78 clean P vs R
    devkeys = {k for k in (key14(s) for s in sp.loc[sp["split"] == "dev", "smiles_std"].dropna().unique()) if k}
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "R"])].reset_index(drop=True)
    s78 = s78[[key14(x) not in devkeys for x in s78["smi"]]].reset_index(drop=True)
    M78 = models({"BAG8": s78["BAG8"].to_numpy(float), "C2": s78["C2"].to_numpy(float)}, np.asarray(gf(list(s78["smi"])), float))
    y78 = (s78["group"] == "P").to_numpy().astype(int)
    perf["E78 (P vs R)"] = {k: float(roc_auc_score(y78, M78[k])) for k in KEYS}
    sty["E78 (P vs R)"] = float(np.median(style(s78.loc[y78 == 1, "smi"])))

    # ---------------- med-chem sets (cluster-weighted AUC vs property-matched decoys)
    def mc_set(name, pos):
        lab = butina(pos)[0]
        own, _ = build_decoys(pos, pool, pm, a.per_pos)
        M = models(scorer(pos), gf(pos))
        idx = np.arange(len(pos))
        perf[name] = {k: cw_mean(np.array([share(M[k][i], M_pool[k][own[i]]) for i in idx]), lab, idx) for k in KEYS}
        sty[name] = float(np.median(style(pos)))

    c_ = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src_, smi_ = col(c_, "source"), col(c_, "smiles", "bindingdb_smiles", "smiles_std")
    c_ = c_[c_[src_].isin(PASSED)]
    if "new_positive" in c_.columns:
        c_ = c_[c_["new_positive"].str.lower().isin(["true", "1", "yes"])]
    mc_set("Icagen", list(c_[c_[smi_].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi_].drop_duplicates()))
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        if len(lst) >= 5:
            mc_set(f"Angelini {n_} (descr.)", lst)

    print(f"\n{'set':24s} {'style':>6s} " + " ".join(f"{k:>6s}" for k in KEYS))
    for s in perf:
        print(f"{s:24s} {sty[s]:6.2f} " + " ".join(f"{perf[s][k]:6.3f}" for k in KEYS))
    g0b = sty["E78 (P vs R)"] < 0.5 and sty["Icagen"] >= 0.5
    print(f"\nG0a detector cross-fit AUC >= 0.90: {g0a}; G0b E78 P style < 0.5 and Icagen style >= 0.5: {g0b}")
    if len(perf) < 5:
        print(f"G1 CANNOT BE RESOLVED ({len(perf)} sets < 5)")
        g1 = False
    else:
        ev = rule_eval(perf, sty)
        print("mean performance over sets: " + ", ".join(f"{k} {v:.3f}" for k, v in ev.items()))
        sets = list(perf)
        brng = np.random.default_rng(SEED)
        rv = np.array([perf[s]["GF"] if sty[s] >= 0.5 else perf[s]["BAG8"] for s in sets])
        for k in ("always_BAG8", "always_CONS", "always_GF"):
            fv = np.array([perf[s][k.split("_")[1]] for s in sets])
            d = [np.mean((rv - fv)[brng.integers(0, len(sets), len(sets))]) for _ in range(a.n_boot)]
            print(f"   RULE - {k}: {ev['RULE'] - ev[k]:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] (descriptive, {len(sets)} sets)")
        best_fixed = max(ev["always_BAG8"], ev["always_GF"], ev["always_CONS"])
        g1 = ev["RULE"] - ev["always_BAG8"] >= 0.02 and ev["RULE"] - ev["always_CONS"] >= 0.02 and ev["RULE"] >= best_fixed - 0.01
        print(f"G1 (rule beats always-BAG8 and always-CONS by >= 0.02 and is within 0.01 of the best fixed choice): {g1}")
    reading = "ROUTING SUPPORTED" if (g0a and g0b and g1) else "DETECTOR ONLY" if (g0a and g0b) else "NOT SHOWN"
    print(f"\nREADING (as declared): {reading}")
    (R / "e143_result.json").write_text(json.dumps(dict(reading=reading, auc_detector=float(auc_d), perf=perf, style=sty), default=float))


if __name__ == "__main__":
    main()
