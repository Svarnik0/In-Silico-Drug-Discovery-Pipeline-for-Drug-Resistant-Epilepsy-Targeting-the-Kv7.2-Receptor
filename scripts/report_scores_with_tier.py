#!/usr/bin/env python
"""
Report C2 scores with the applicability-domain tier next to them (E23/E25). The tier is a CAUTION COLUMN: it never changes the ranking and
never removes a compound. Ranking is by the C2 score only.

Inputs (either form):
  A) a library file already flagged by `applicability_domain.py --library ...` that also holds a score column:
        python scripts/report_scores_with_tier.py --table reports/ad_flags_library.csv --score-col score_C2 --id-col cid
  B) a score file plus the flag file, joined on the id column:
        python scripts/report_scores_with_tier.py --table scores.csv --flags reports/ad_flags_library.csv --id-col cid --score-col score_C2
  C) dev out-of-fold scores (no flags file needed):
        python scripts/report_scores_with_tier.py --dev
Output: <out> (default reports/scores_with_tier.csv) with columns rank, id, score, score_pct, tier_label, sim_k5, sim_pos, n_desc_outside; top-N printed.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import DIRS, ensure_directories

LABEL = {
    "LESS_RELIABLE": "LESS RELIABLE (far from the library)",
    "ANALOG_SUPPORTED": "near a known positive",
    "IN_DOMAIN": "in domain",
    "UNKNOWN": "UNKNOWN (not standardised)",
}
NOTE = ("Tier is a caution, not a filter. Measured on the HTS library: LESS_RELIABLE compounds were ranked worse (dev AUC gap 0.07; locked gap 0.06, "
        "post hoc). 'near a known positive' says only that a similar active exists, not that the score is more accurate. "
        "On a different library the tier thresholds are untested.")


def build(df, id_col, score_col, tier_col, sk5, spos, nout):
    out = pd.DataFrame({
        "id": df[id_col].astype(str),
        "score": df[score_col].astype(float),
    })
    out["score_pct"] = rankdata(out["score"]) / len(out)
    out["tier"] = df[tier_col].fillna("UNKNOWN").to_numpy()
    out["tier_label"] = out["tier"].map(LABEL).fillna(out["tier"])
    out["sim_k5"] = df[sk5].to_numpy() if sk5 in df else np.nan
    out["sim_pos"] = df[spos].to_numpy() if spos in df else np.nan
    out["n_desc_outside"] = df[nout].to_numpy() if nout in df else np.nan
    out = out.sort_values("score", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table")
    ap.add_argument("--flags")
    ap.add_argument("--dev", action="store_true", help="use dev out-of-fold C2 scores and tiers (reports/hts_ad_dev_flags.csv)")
    ap.add_argument("--id-col", default="cid")
    ap.add_argument("--score-col", default="score_C2")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out")
    args = ap.parse_args()
    ensure_directories()
    if args.dev:
        df = pd.read_csv(DIRS["reports"] / "hts_ad_dev_flags.csv")
        out = build(df, "cid", "score_C2", "tier", "sim_k5", "sim_pos", "n_out")
    else:
        if not args.table:
            raise SystemExit("Give --table (and --flags if the table has no ad_tier column) or use --dev.")
        df = pd.read_csv(args.table)
        if args.flags:
            fl = pd.read_csv(args.flags)
            df = df.merge(fl[[c for c in fl.columns if c == args.id_col or c.startswith("ad_")]], on=args.id_col, how="left", validate="one_to_one")
        if "ad_tier" not in df:
            raise SystemExit("No ad_tier column: run applicability_domain.py --library first, or pass --flags.")
        out = build(df, args.id_col, args.score_col, "ad_tier", "ad_sim_k5", "ad_sim_pos", "ad_n_desc_outside")
    path = args.out or str(DIRS["reports"] / "scores_with_tier.csv")
    out.to_csv(path, index=False)
    show = out.head(args.top)[["rank", "id", "score", "score_pct", "tier_label", "sim_k5", "sim_pos"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    top = out.head(args.top)
    print(f"\nIn the top {len(top)}: " + ", ".join(f"{t}={int((top['tier'] == t).sum())}" for t in LABEL if (top['tier'] == t).any()))
    print(f"Whole table: " + ", ".join(f"{t}={int((out['tier'] == t).sum())}" for t in LABEL if (out['tier'] == t).any()))
    print(NOTE)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
