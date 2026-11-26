#!/usr/bin/env python
"""
E139 (declared in docs/experiment_log.md BEFORE it is run): replication attempt of the E138 B1 lead (rank/z average of BAG8 and GF beats BAG8 at the top of a ranking: +0.078 [+0.008, +0.165] at the top 90 of E78 P+R) on the Icagen set, which E138 did not use. Evaluation only; no model trained; scores and decoys as in E105 (decoy pool of 28,965 MLSMR compounds, 50 property-matched decoys per positive, E62 protocol, cluster-weighted means with series bootstrap).
Per positive: share = fraction of its own decoys that it outscores (ties count half). TOP-DECILE HIT = share >= 0.90. Scores: BAG8; GF; CONS = (z(BAG8) + z(GF)) / 2 with z over the decoy pool (as in E105).
Gate R1: cluster-weighted top-decile hit rate of CONS minus that of BAG8 >= +0.05 with the series-bootstrap (5,000 draws) lower bound > 0 -> REPLICATES; difference <= -0.05 with upper bound < 0 -> OPPOSITE; otherwise NOT REPLICATED.
Descriptive (no gate): the same difference for GF alone minus BAG8 and CONS minus GF (does the blend add anything beyond the better single score?); cw-AUC (mean share) of the three; number of positives and series.
Limits stated now: (1) on Icagen GF is already far better than BAG8 (E103: cw-AUC 0.858 vs 0.746), so a blend gaining over BAG8 is expected from GF alone; this is therefore a weak replication of the BAG8-versus-blend claim and the descriptive CONS - GF line decides whether the BLEND adds anything; (2) Icagen has 80 positives in 8 series, so the bootstrap is over 8 series; (3) the E116 ChEMBL set remains the second, independent chance and is not used here.
Predictions: R1 REPLICATES ~55 % (GF alone lifts the blend); NOT REPLICATED ~42 %; OPPOSITE ~3 %. CONS - GF top-decile difference ~0 (within +-0.05) ~70 %.
Usage: python scripts\\e139_blend_icagen_replication.py [--workers 8] [--n-boot 5000] [--per-pos 50]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem

from analog_ranking_suite import build_scorer
from chembl_variant_eval import build_decoys
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from gf_followup_eval import GF
from icagen_eval import PASSED, boot, col, cw_mean
from transfer_chembl_test import SEED

HIT = 0.90
DELTA = 0.05


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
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
    mu = {"BAG8": S_pool["BAG8"].mean(), "GF": np.nanmean(g_pool)}
    sd = {"BAG8": S_pool["BAG8"].std() + 1e-9, "GF": np.nanstd(g_pool) + 1e-9}

    def models(S, g):
        zb, zg = (S["BAG8"] - mu["BAG8"]) / sd["BAG8"], (g - mu["GF"]) / sd["GF"]
        return {"BAG8": np.asarray(S["BAG8"], float), "GF": np.asarray(g, float), "CONS": (zb + zg) / 2}

    M_pool = models(S_pool, g_pool)
    c_ = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src_, smi_ = col(c_, "source"), col(c_, "smiles", "bindingdb_smiles", "smiles_std")
    c_ = c_[c_[src_].isin(PASSED)]
    if "new_positive" in c_.columns:
        c_ = c_[c_["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c_[c_[smi_].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi_].drop_duplicates())
    lab = butina(ic)[0]
    own, _ = build_decoys(ic, pool, pm, a.per_pos)
    M = models(scorer(ic), gf(ic))
    per = {k: np.array([share(M[k][i], M_pool[k][own[i]]) for i in range(len(ic))]) for k in M}
    hit = {k: (per[k] >= HIT).astype(float) for k in per}
    idx = np.arange(len(ic))
    print(f"Icagen {len(ic)} positives, {len(np.unique(lab))} series")
    print("cw-AUC (mean share): " + "  ".join(f"{k} {cw_mean(per[k], lab, idx):.3f}" for k in per))
    print(f"cw top-decile hit rate (share >= {HIT}): " + "  ".join(f"{k} {cw_mean(hit[k], lab, idx):.3f}" for k in hit))
    res = {}
    for a_, b_, tag in (("CONS", "BAG8", "R1"), ("GF", "BAG8", "descr"), ("CONS", "GF", "descr")):
        d = cw_mean(hit[a_] - hit[b_], lab, idx)
        lo, hi = boot(hit[a_], lab, idx, a.n_boot, rng, w=hit[b_])
        res[f"{a_}-{b_}"] = (d, lo, hi)
        print(f"   top-decile hit rate {a_} - {b_}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("   (gate R1)" if tag == "R1" else ""))
    d, lo, hi = res["CONS-BAG8"]
    reading = "REPLICATES" if (d >= DELTA and lo > 0) else "OPPOSITE" if (d <= -DELTA and hi < 0) else "NOT REPLICATED"
    print(f"\nREADING (as declared): {reading}")
    (R / "e139_result.json").write_text(json.dumps(dict(reading=reading, res=res), default=float))


if __name__ == "__main__":
    main()
