#!/usr/bin/env python
"""
Follow-up to the applicability-domain flag (docs/experiment_log.md, E23 follow-up; POST HOC and descriptive, not a gate).

1. Component split (dev only): which part of the flag carries the AUC gap?
     neither      sim_k5 >= T_SIM and n_out < N_OUT
     sim_k5 only  sim_k5 <  T_SIM and n_out < N_OUT
     n_out only   sim_k5 >= T_SIM and n_out >= N_OUT
     both
   For each group: n, positives, C2 within-fold-rank AUC with a cluster-bootstrap CI, and the AUC difference "neither" minus the group.
2. Locked confirmation (--locked-confirm): the flag thresholds are FROZEN (reports/hts_ad_thresholds.json from the full dev run); locked compounds
   are scored against a DEV-only reference (the same data C2 was trained on). C2 scores come from reports/hts_locked_scores.csv, so nothing is
   re-fitted. Only allowed after the single locked test is done (reports/hts_locked_done.json exists); each run appends a line to
   reports/test_fold_access.log. The result is descriptive: the locked test is already consumed, so this is not a pre-declared gate.

Usage: python scripts/ad_followup.py                      (dev component split)
       python scripts/ad_followup.py --locked-confirm     (adds the locked confirmation and logs the access)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from applicability_domain import (N_OUT, FROZEN_DESCRIPTORS, SEED, assign_tier, clusters_for_dev, count_outside, descriptor_bounds,
                                  fingerprint_matrix, safe_auc, similarity_features)
from chem_utils import descriptor_table
from common import DIRS, ensure_directories
from metrics import roc_auc
from stats_utils import cluster_bootstrap


def group_table(y, s, clusters, groups, n_boot, rng, title):
    """AUC per named boolean group plus 'first group minus group' differences (the first group is the reference)."""
    names = list(groups)
    ref = names[0]
    print(f"\n{title}")
    print(f"{'group':14s} {'n':>7s} {'pos':>5s} {'pos_share':>9s}   AUC [95% CI]               first group - group [95% CI]")
    rows = []
    for g in names:
        m = groups[g]
        n_pos = int(y[m].sum())
        if n_pos >= 2 and (1 - y[m]).sum() >= 2:
            vals = cluster_bootstrap(y[m], clusters[m], lambda i, yy=y[m], ss=s[m]: roc_auc(yy[i], ss[i]), n_boot, rng)
            lo, hi = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) >= 50 else (np.nan, np.nan)
            auc = safe_auc(y[m], s[m])
        else:
            auc = lo = hi = np.nan
        d = dlo = dhi = np.nan
        if g != ref and np.isfinite(auc) and n_pos >= 5:
            def contrast(idx, a=groups[ref], b=m):
                ia, ib = idx[a[idx]], idx[b[idx]]
                return safe_auc(y[ia], s[ia]) - safe_auc(y[ib], s[ib])
            vals = cluster_bootstrap(y, clusters, contrast, n_boot, rng)
            vals = vals[np.isfinite(vals)]
            d = contrast(np.arange(len(y)))
            if len(vals) >= 50:
                dlo, dhi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        rows.append({"group": g, "n": int(m.sum()), "n_pos": n_pos, "pos_share": n_pos / max(int(m.sum()), 1), "auc": auc, "ci_lo": lo, "ci_hi": hi,
                     "diff_vs_neither": d, "diff_lo": dlo, "diff_hi": dhi})
        diff_txt = "reference" if g == ref else f"{d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        print(f"{g:14s} {int(m.sum()):7d} {n_pos:5d} {n_pos / max(int(m.sum()), 1):9.4f}   {auc:6.3f} [{lo:.3f}, {hi:.3f}]      {diff_txt}")
    return rows


def components(sim_k5, n_out, t_sim):
    low_k5, high_n = sim_k5 < t_sim, n_out >= N_OUT
    return {"neither": ~low_k5 & ~high_n, "sim_k5 only": low_k5 & ~high_n, "n_out only": ~low_k5 & high_n, "both": low_k5 & high_n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locked-confirm", action="store_true")
    ap.add_argument("--n-boot", type=int, default=500)
    args = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    rng = np.random.default_rng(SEED)

    th = json.loads((R / "hts_ad_thresholds.json").read_text(encoding="utf-8"))
    if th.get("quick"):
        raise SystemExit("hts_ad_thresholds.json came from --quick; run the full applicability_domain.py first.")
    t_sim = th["T_SIM"]
    print(f"Frozen thresholds: T_SIM = {t_sim:.3f}, N_OUT >= {N_OUT} (dev verdict: {th['dev_verdict']})")

    split = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    dev = split[split["split"] == "dev"].reset_index(drop=True)
    flags = pd.read_csv(R / "hts_ad_dev_flags.csv")
    dev = dev.merge(flags[["cid", "score_C2", "sim_pos", "sim_k5", "n_out"]], on="cid", how="inner", validate="one_to_one")
    y, folds = dev["label"].to_numpy().astype(int), dev["dev_fold"].to_numpy().astype(int)
    ranks = np.zeros(len(dev))
    for f in np.unique(folds):
        i = np.where(folds == f)[0]
        ranks[i] = rankdata(dev["score_C2"].to_numpy()[i]) / len(i)
    if "cluster" in dev.columns:
        clusters = dev["cluster"].astype(str).to_numpy()
    else:
        print("No cluster column in hts_split.csv: rebuilding Butina clusters (positives) as in evaluate_hts.py")
        clusters = clusters_for_dev(dev, fingerprint_matrix(dev["smiles_std"].tolist()))

    results = {"thresholds": th}
    results["dev_components"] = group_table(y, ranks, clusters, components(dev["sim_k5"].to_numpy(), dev["n_out"].to_numpy(), t_sim),
                                            args.n_boot, rng, "DEV component split (C2 within-fold rank percentiles)")
    print("\nReading guide: if only one component shows a clear gap against 'neither', that component carries the flag; "
          "if 'both' is far worse than either alone, the effect is additive.")

    if args.locked_confirm:
        marker = R / "hts_locked_done.json"
        if not marker.exists():
            raise SystemExit("The locked test has not been run (no hts_locked_done.json); the locked rows stay untouched.")
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        with open(R / "test_fold_access.log", "a", encoding="utf-8") as log:
            log.write(f"{stamp} HTS locked rows ad_followup.py post hoc AD confirmation (descriptive, no gate) {' '.join(sys.argv)}\n")
        lock = split[split["split"] == "locked"].reset_index(drop=True)
        ls = pd.read_csv(R / "hts_locked_scores.csv")[["cid", "score_C2", "cluster"]].rename(columns={"cluster": "cluster_ls"})
        lock = lock.merge(ls, on="cid", how="inner", validate="one_to_one")
        yl = lock["label"].to_numpy().astype(int)
        cl = lock["cluster_ls"].astype(str).to_numpy()
        print(f"\nLocked rows loaded for this POST HOC check: {len(lock)} ({int(yl.sum())} positives); access logged.")

        fp_dev = fingerprint_matrix(dev["smiles_std"].tolist())
        fp_lock = fingerprint_matrix(lock["smiles_std"].tolist())
        sim_pos, sim_k5 = similarity_features(fp_lock, fp_dev, fp_dev[y == 1])
        desc_dev = descriptor_table(dev["smiles_std"].tolist(), False)[FROZEN_DESCRIPTORS]
        n_out = count_outside(descriptor_table(lock["smiles_std"].tolist(), False)[FROZEN_DESCRIPTORS], descriptor_bounds(desc_dev))
        tier = assign_tier(sim_pos, sim_k5, n_out, t_sim)
        sl = lock["score_C2"].to_numpy()

        tiers = {t: tier == t for t in ["ANALOG_SUPPORTED", "IN_DOMAIN", "LESS_RELIABLE"]}
        # reference group first for the contrast: everything that is not LESS_RELIABLE
        tg = {"not_LESS_REL": tier != "LESS_RELIABLE", "LESS_RELIABLE": tier == "LESS_RELIABLE"}
        results["locked_tiers"] = group_table(yl, sl, cl, {**tg, **tiers}, args.n_boot, rng,
                                              "LOCKED confirmation by tier (frozen thresholds, dev reference, raw C2 score) - descriptive")
        results["locked_components"] = group_table(yl, sl, cl, components(sim_k5, n_out, t_sim), args.n_boot, rng,
                                                   "LOCKED component split - descriptive")
        d = [r for r in results["locked_tiers"] if r["group"] == "LESS_RELIABLE"][0]
        print(f"\nLocked: AUC(not LESS_RELIABLE) - AUC(LESS_RELIABLE) = {d['diff_vs_neither']:+.3f} [{d['diff_lo']:+.3f}, {d['diff_hi']:+.3f}] "
              f"(dev was {th['contrast']['diff']:+.3f}). Post hoc: report it as confirmation or non-confirmation, not as a gate.")
        print(f"Locked share of positives flagged: {100 * yl[tier == 'LESS_RELIABLE'].sum() / max(yl.sum(), 1):.1f}% (dev {100 * th['contrast']['n_pos_less_reliable'] / max(int(y.sum()), 1):.1f}%)")

    (R / "hts_ad_followup.json").write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("\nSaved reports/hts_ad_followup.json")


if __name__ == "__main__":
    main()
