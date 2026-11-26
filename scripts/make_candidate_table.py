#!/usr/bin/env python
"""
Build a table of the top-ranked compounds WITH their structures, ready for the Phase 3 filters (predict_admet.py, practical_filters.py).

Joins reports/scores_with_tier.csv (from report_scores_with_tier.py --dev) to data/processed/hts_split.csv (structures) on the compound id and keeps the
top N by C2 score. Output: reports/top_candidates.csv with columns rank, cid, smiles, score_C2, score_pct, tier, tier_label, sim_k5, sim_pos.

These are DEV out-of-fold scores of known HTS-library compounds (including known actives), so running the filters on this table tests the filter
pipeline on realistic chemistry; it is not a screen of new compounds. For a new library, score it with C2 first, then flag it with applicability_domain.py.

Usage: python scripts/make_candidate_table.py --top 500
"""
from __future__ import annotations

import argparse

import pandas as pd

from common import DIRS, ensure_directories


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--scores", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    sc = pd.read_csv(a.scores or R / "scores_with_tier.csv")
    sp = pd.read_csv(DIRS["processed"] / "hts_split.csv")[["cid", "smiles_std"]]
    sc["id"], sp["cid"] = sc["id"].astype(str), sp["cid"].astype(str)
    tab = sc.merge(sp, left_on="id", right_on="cid", how="left", validate="one_to_one")
    miss = int(tab["smiles_std"].isna().sum())
    if miss:
        print(f"WARNING: {miss} ids have no structure in hts_split.csv and are dropped.")
    tab = tab.dropna(subset=["smiles_std"]).sort_values("score", ascending=False).head(a.top)
    out = tab.rename(columns={"smiles_std": "smiles", "score": "score_C2"})[
        ["rank", "cid", "smiles", "score_C2", "score_pct", "tier", "tier_label", "sim_k5", "sim_pos"]]
    path = a.out or str(R / "top_candidates.csv")
    out.to_csv(path, index=False)
    print(f"Saved {path}: {len(out)} compounds. Tiers: {out['tier'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
