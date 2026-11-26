#!/usr/bin/env python
"""
E100: top-N purity. The E92 operating point (keep 90 % of clean, remove 19 % of artefacts) is a threshold view. A shortlist takes the top of a ranking. Among retested hits ranked by a dev-trained score, is the share of parental-cell artefacts in the top N lower than in the whole pool? Declared in docs/experiment_log.md BEFORE it is run.
Data: reports/e78_scores.csv, non-dev groups P (clean) and H_art (artefact) only (about 129 + 333), columns BAG8, C2, B0, NN (all fitted on dev HTS only; nothing is trained here). Higher score = more hit-like / clean-preferred (BAG8 prefers P, E91). Butina-0.50 clusters for a cluster bootstrap (3000) of (artefact share in top k) - (artefact share in the pool), where k is kept at the same fraction of the pool in each resample.
Usage: python scripts/topn_purity_eval.py [--n-boot 3000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from artefact_rules_eval import butina_labels, SEED
from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
MODELS = ["BAG8", "C2", "B0", "NN"]
KS = [25, 50, 100, 200]
PRIMARY_K, GATE_DROP = 50, 0.10


def share_top(art, score, k):
    k = int(max(1, min(k, len(art))))
    return float(art[np.argsort(-score, kind="stable")[:k]].mean())


def boot_diff(art, score, lab, k, n_boot, rng):
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    n = len(art)
    out = []
    for _ in range(n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        out.append(share_top(art[ix], score[ix], round(k * len(ix) / n)) - art[ix].mean())
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=3000)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    rng = np.random.default_rng(SEED)
    s = pd.read_csv(R / "e78_scores.csv")
    s = s[s["group"].isin(["P", "H_art"])].reset_index(drop=True)
    art = (s["group"] == "H_art").to_numpy().astype(float)
    n = len(s)
    base = float(art.mean())
    lab = butina_labels([Chem.MolFromSmiles(x) for x in s["smi"]])
    print(f"pool: P {int((art == 0).sum())}, H_art {int(art.sum())} (n {n}); artefact share in the whole pool {100 * base:.1f} %; Butina-0.50 clusters {len(np.unique(lab))}")
    print("\n== artefact share among the top k by score (lower = purer), difference to the pool share [cluster-bootstrap 95 % interval]")
    res = {}
    for m in MODELS:
        sc = s[m].to_numpy(float)
        for k in KS:
            if k >= n:
                continue
            sh = share_top(art, sc, k)
            lo, hi = boot_diff(art, sc, lab, k, a.n_boot, rng)
            res[(m, k)] = (sh, sh - base, lo, hi)
            print(f"   {m:5s} top {k:3d}: {100 * sh:5.1f} %  ({100 * (sh - base):+5.1f} pp) [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    print("\n== descriptive: expected by chance, top 50 of this pool has an artefact share of about "
          f"{100 * base:.0f} % +- {100 * 1.96 * np.sqrt(base * (1 - base) / 50):.0f} pp (binomial, 95 %)")
    sh, d, lo, hi = res[("BAG8", PRIMARY_K)]
    ok = d <= -GATE_DROP and hi < 0
    print("\n== PRE-DECLARED READING (E100), descriptive; nothing adopted ==")
    print(f"   BAG8 top {PRIMARY_K}: artefact share {100 * sh:.1f} % vs pool {100 * base:.1f} %: difference {100 * d:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]; gate (difference <= -{int(100 * GATE_DROP)} pp AND upper bound < 0): {ok}")
    print("   scope: retested hits only; the pool is not the whole library and the share in a real shortlist also depends on unretested compounds (status unknown)")


if __name__ == "__main__":
    main()
