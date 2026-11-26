#!/usr/bin/env python
"""
E105: does AGREEMENT of BAG8 and GF rank positives better than either score alone? Declared in docs/experiment_log.md BEFORE it is run.
Scores (no tuning, equal weights; z over the 28,965-compound MLSMR decoy pool as in E69/E103):
  CONS     = (z(BAG8) + z(GF)) / 2        (primary)
  CONS_MIN = min(z(BAG8), z(GF))          (secondary, descriptive: 'both must agree')
Controls: BAG8 and EN_GF = (z(C2) + z(GF)) / 2 (the better of the two by point estimate is the control).
Gated sets (neither is an Angelini use): G1 non-dev E78 P vs R (cluster bootstrap), G2 Icagen vs MLSMR decoys (E62 protocol, series bootstrap), G3 agreement enrichment on E78 P+R.
Angelini (S2, S3, S5a, S5b): DESCRIPTIVE ONLY. Both components already used their Angelini confirmation (BAG8 E72, EN_GF E69); the consensus is a derived blend of two scores that were seen there, so it is not an independent test and is not a new use.
Usage: python scripts/consensus_eval.py [--workers 8] [--n-boot 3000] [--per-pos 50]   (uses the E103 GF cache; Angelini GF logits are new and are predicted once)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem

from analog_ranking_suite import build_scorer
from artefact_rules_eval import butina_labels
from chembl_variant_eval import FILES, build_decoys, load_smiles
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from gf_followup_eval import GF, auc
from icagen_eval import PASSED, boot, col, cw_mean
from transfer_chembl_test import SEED

KEYS = ("BAG8", "GF", "EN_GF", "CONS", "CONS_MIN")
G1_MIN, G2_MIN, G3_MIN = 0.01, 0.01, 1.25


def agree_ratio(y, sb, sg, q=0.90):
    """positive rate among compounds in the top 10 % of BOTH scores divided by the rate among those in the top 10 % of exactly ONE."""
    a, b = sb >= np.quantile(sb, q), sg >= np.quantile(sg, q)
    both, one = a & b, a ^ b
    if both.sum() < 5 or one.sum() < 5:
        return np.nan, np.nan, np.nan
    rb, ro = float(y[both].mean()), float(y[one].mean())
    return (rb / ro if ro > 0 else np.nan), rb, ro


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=3000)
    ap.add_argument("--per-pos", type=int, default=50)
    a = ap.parse_args()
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
    mu = {"C2": S_pool["C2"].mean(), "BAG8": S_pool["BAG8"].mean(), "GF": np.nanmean(g_pool)}
    sd = {"C2": S_pool["C2"].std() + 1e-9, "BAG8": S_pool["BAG8"].std() + 1e-9, "GF": np.nanstd(g_pool) + 1e-9}

    def models(S, g):
        zc, zb, zg = (S["C2"] - mu["C2"]) / sd["C2"], (S["BAG8"] - mu["BAG8"]) / sd["BAG8"], (g - mu["GF"]) / sd["GF"]
        return {"BAG8": np.asarray(S["BAG8"], float), "GF": g, "EN_GF": (zc + zg) / 2, "CONS": (zb + zg) / 2, "CONS_MIN": np.minimum(zb, zg)}

    M_pool = models(S_pool, g_pool)

    def cw_sets(pos, lab, tag):
        own, _ = build_decoys(pos, pool, pm, a.per_pos)
        M = models(scorer(pos), gf(pos))
        per = {k: np.array([share(M[k][i], M_pool[k][own[i]]) for i in range(len(pos))]) for k in KEYS}
        idx = np.arange(len(pos))
        return per, {k: cw_mean(per[k], lab, idx) for k in KEYS}, idx

    # ---------------- G2: Icagen
    c_ = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src_, smi_ = col(c_, "source"), col(c_, "smiles", "bindingdb_smiles", "smiles_std")
    c_ = c_[c_[src_].isin(PASSED)]
    if "new_positive" in c_.columns:
        c_ = c_[c_["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c_[c_[smi_].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi_].drop_duplicates())
    lab_ic = butina(ic)[0]
    print(f"\n================ G2: Icagen ({len(ic)} positives, {len(np.unique(lab_ic))} series) vs MLSMR decoys ================")
    per, cw, idx = cw_sets(ic, lab_ic, "icagen")
    print("   cw-AUC: " + "  ".join(f"{k} {cw[k]:.3f}" for k in KEYS))
    ctl = "BAG8" if cw["BAG8"] >= cw["EN_GF"] else "EN_GF"
    d, ci = cw_mean(per["CONS"] - per[ctl], lab_ic, idx), boot(per["CONS"], lab_ic, idx, a.n_boot, rng, w=per[ctl])
    print(f"   control (better of BAG8 / EN_GF) = {ctl};  CONS - {ctl} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    g2 = d >= G2_MIN and ci[0] > 0
    print(f"   GATE G2 (>= +{G2_MIN:.2f}, lower bound > 0): {g2}")

    # ---------------- G1 and G3: E78 non-dev P vs R
    print("\n================ G1 / G3: non-dev E78 P vs R ================")
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "R"])].reset_index(drop=True)
    g78 = gf(list(s78["smi"]))
    S78 = {"C2": s78["C2"].to_numpy(float), "BAG8": s78["BAG8"].to_numpy(float)}
    M78 = models(S78, g78)
    y = (s78["group"] == "P").to_numpy().astype(int)
    lab78 = butina_labels([Chem.MolFromSmiles(x) for x in s78["smi"]])
    ids = np.unique(lab78)
    mem = {c: np.where(lab78 == c)[0] for c in ids}
    pt = {k: auc(y, M78[k]) for k in KEYS}
    print(f"   P {int(y.sum())}, R {int((1 - y).sum())};  AUC P vs R: " + "  ".join(f"{k} {pt[k]:.3f}" for k in KEYS))
    ctl1 = "BAG8" if pt["BAG8"] >= pt["EN_GF"] else "EN_GF"
    arr, rat = [], []
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        arr.append(auc(y[ix], M78["CONS"][ix]) - auc(y[ix], M78[ctl1][ix]))
        rat.append(agree_ratio(y[ix], M78["BAG8"][ix], M78["GF"][ix])[0])
    lo, hi = np.nanpercentile(arr, [2.5, 97.5])
    d1 = pt["CONS"] - pt[ctl1]
    print(f"   control = {ctl1};  CONS - {ctl1} {d1:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    g1 = d1 >= G1_MIN and lo > 0
    print(f"   GATE G1 (>= +{G1_MIN:.2f}, lower bound > 0): {g1}")
    r0, rb, ro = agree_ratio(y, M78["BAG8"], M78["GF"])
    rl, rh = np.nanpercentile(rat, [2.5, 97.5])
    a_, b_ = M78["BAG8"] >= np.quantile(M78["BAG8"], .9), M78["GF"] >= np.quantile(M78["GF"], .9)
    print(f"   top 10 % sets (P prevalence overall {y.mean():.3f}): BAG8 alone {y[a_].mean():.3f} (n {int(a_.sum())}), GF alone {y[b_].mean():.3f} (n {int(b_.sum())}), both {rb:.3f} (n {int((a_ & b_).sum())}), exactly one {ro:.3f} (n {int((a_ ^ b_).sum())})")
    print(f"   agreement ratio (both / exactly one) {r0:.2f} [{rl:.2f}, {rh:.2f}]")
    g3 = bool(r0 >= G3_MIN and rl > 1.0)
    print(f"   GATE G3 (ratio >= {G3_MIN}, lower bound > 1): {g3}")
    print("   note: G3 shows whether agreement is a useful triage tier; it cannot show that the consensus beats a single score (that is G1/G2).")

    # ---------------- Angelini: descriptive only
    print("\n================ Angelini (DESCRIPTIVE ONLY: both component uses are already spent; derived blend, not a confirmation) ================")
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        if len(lst) < 5:
            continue
        lab = butina(lst)[0]
        per_a, cw_a, _ = cw_sets(lst, lab, n_)
        print(f"   {n_:4s} n {len(lst):3d}  cw-AUC " + "  ".join(f"{k} {cw_a[k]:.3f}" for k in KEYS))

    ok = g1 and g2 and g3
    print("\n== PRE-DECLARED READING (E105), descriptive; nothing adopted ==")
    print(f"   G1 {g1}   G2 {g2}   G3 {g3}   -> consensus lead (G1 and G2 and G3): {ok}")
    print("   style robustness of CONS was NOT tested (inherits the E103 style caveat of GF).")
    pd.DataFrame([{"G1": g1, "G2": g2, "G3": g3, "d1": d1, "d2": d, "ratio": r0}]).to_csv(R / "e105_summary.csv", index=False)


if __name__ == "__main__":
    main()
