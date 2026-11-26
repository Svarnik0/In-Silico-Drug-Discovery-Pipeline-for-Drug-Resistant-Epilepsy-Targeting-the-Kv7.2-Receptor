#!/usr/bin/env python
"""
E99: external frequent-hitter score (Badapple 2.0) as a predictor of parental-cell artefacts. Declared in docs/experiment_log.md BEFORE it is run.
Input: reports/e84_retested_for_upload.csv (id, group, smi: P and H_art, the structures submitted to Badapple) and the Badapple output saved by the user (CSV with a score column; matched by 'id' if present, otherwise by canonical SMILES).
The score direction is fixed in advance: higher Badapple score = more promiscuous = predicted artefact (H_art = 1). No flipping after the fact.
Usage: python scripts/badapple_eval.py --scores reports/badapple_output.csv --score-col pScore [--smiles-col smiles] [--n-boot 3000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score

from artefact_rules_eval import butina_labels, cl_boot, feats, SEED
from artefact_signals_eval import cv_logit
from chem_utils import standardize
from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
GATE_AUC, GATE_INC, GATE_COV = 0.60, 0.05, 0.70


def canon(s):
    m = standardize(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--score-col", required=True)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--smiles-col", default=None)
    ap.add_argument("--n-boot", type=int, default=3000)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    rng = np.random.default_rng(SEED)
    g = pd.read_csv(R / "e84_retested_for_upload.csv")
    s = pd.read_csv(a.scores)
    if a.score_col not in s.columns:
        raise SystemExit(f"score column '{a.score_col}' not in {list(s.columns)}")
    s["_v"] = pd.to_numeric(s[a.score_col], errors="coerce")
    if a.id_col in s.columns and s[a.id_col].astype(str).isin(set(g["id"])).mean() > 0.5:
        mp = s.drop_duplicates(a.id_col).set_index(a.id_col)["_v"]
        g["score"] = g["id"].map(mp)
        how = f"id column '{a.id_col}'"
    elif a.smiles_col and a.smiles_col in s.columns:
        s["_c"] = [canon(x) for x in s[a.smiles_col]]
        mp = s.dropna(subset=["_c"]).drop_duplicates("_c").set_index("_c")["_v"]
        g["score"] = [mp.get(canon(x)) for x in g["smi"]]
        how = f"canonical SMILES column '{a.smiles_col}'"
    else:
        raise SystemExit("cannot match: no usable id column and no --smiles-col (stop)")
    y = (g["group"] == "H_art").astype(int).to_numpy()
    sc = g["score"].to_numpy(float)
    have = np.isfinite(sc)
    print(f"matched by {how}; P {int((y == 0).sum())}, H_art {int(y.sum())}")
    cov, cov_p, cov_a = float(have.mean()), float(have[y == 0].mean()), float(have[y == 1].mean())
    print(f"coverage (a Badapple score returned): all {100 * cov:.0f} %, P {100 * cov_p:.0f} %, H_art {100 * cov_a:.0f} %")
    mols = [standardize(x) for x in g["smi"]]
    lab = butina_labels(mols)
    F = pd.DataFrame([feats(m) for m in mols]).to_numpy(float)
    print(f"Butina-0.50 clusters {len(np.unique(lab))}")
    # univariate, scored compounds only
    A = roc_auc_score(y[have], sc[have])
    lo, hi = cl_boot(y[have], sc[have], lab[have], a.n_boot, rng)
    print(f"\n== univariate Badapple score, H_art positive, scored compounds only (n {int(have.sum())}): AUC {A:.3f} [{lo:.3f}, {hi:.3f}]")
    # increment over properties (missing score -> median + indicator, all compounds)
    med = float(np.nanmedian(sc)) if have.any() else 0.0
    X2 = np.column_stack([F, np.where(have, sc, med), (~have).astype(float)])
    o0, o1 = cv_logit(F, y, lab), cv_logit(X2, y, lab)
    a0, a1 = max(roc_auc_score(y, o0), 0.5), roc_auc_score(y, o1)
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    d = []
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        if 0 < y[ix].sum() < len(ix):
            d.append(roc_auc_score(y[ix], o1[ix]) - max(roc_auc_score(y[ix], o0[ix]), 0.5))
    dlo, dhi = np.percentile(d, [2.5, 97.5])
    print(f"== cluster-grouped CV, all compounds: properties-only {a0:.3f} (floored at 0.5); properties + Badapple {a1:.3f}; increment {a1 - a0:+.3f} [{dlo:+.3f}, {dhi:+.3f}]")
    print("\n== PRE-DECLARED READING (E99), descriptive; nothing adopted ==")
    g_cov = cov >= GATE_COV and cov_p >= GATE_COV and cov_a >= GATE_COV
    g_auc = A >= GATE_AUC and lo > 0.5
    g_inc = (a1 - a0) >= GATE_INC and dlo > 0
    print(f"   coverage >= {GATE_COV:.0%} overall and in each class: {g_cov}; univariate AUC >= {GATE_AUC} with lower bound > 0.5: {g_auc}; increment >= {GATE_INC} with lower bound > 0: {g_inc}  ->  OVERALL {g_cov and g_auc and g_inc}")


if __name__ == "__main__":
    main()
