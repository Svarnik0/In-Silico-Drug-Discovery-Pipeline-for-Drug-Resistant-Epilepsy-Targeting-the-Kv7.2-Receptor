#!/usr/bin/env python
"""
E110 (reconciliation, no gate): why does the E102 part-4 AUC (0.602, test rows = e78_scores P / H_art) differ from the E106 forward AUC (0.571, test = unique non-dev structures of the E102 pool)? Declared in docs/experiment_log.md BEFORE it is run.
Hypothesis L: some e78_scores P / H_art rows are structures that the E102 part-4 artefact model was TRAINED on (dev by CID in the pool, non-dev by the e78_scores definition), i.e. train/test overlap that inflated 0.602.
Method: same model as E102 part 4 (logistic C 0.1, class-balanced, log1p Morgan counts, trained on the dev retested hits of the pool, dev by CID); test rows = reports/e78_scores.csv P and H_art rows. Overlap by InChIKey connectivity block between the test rows and the training structures. Report the counts, and the AUC on (i) all test rows (E102: 0.602), (ii) rows NOT in the training set, (iii) rows in the training set.
Reading rule (fixed now): hypothesis L is supported if >= 10 test rows are in the training set AND the AUC on the non-overlapping rows is lower than on all rows by >= 0.015; if so the E102 part-4 figures (0.602, increment +0.027) are restated with the non-overlapping rows. If fewer than 10 rows overlap, the difference between 0.602 and 0.571 comes from the different test populations, not leakage, and the counts of rows present in one list but not the other are reported.
Usage: python scripts/e102_leak_check.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from analog_ranking_suite import counts_fp
from artefact_alternatives_eval import load_pool
from chem_utils import standardize
from common import DIRS, ensure_directories


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def main():
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    g, y, _ = load_pool(R)
    sp = pd.read_csv(P_ / "hts_split.csv")
    cc = [c for c in sp.columns if c.lower() in ("cid", "pubchem_cid")][0]
    devc = set(pd.to_numeric(sp.loc[sp["split"] == "dev", cc], errors="coerce").dropna().astype(int))
    indev = g["cid"].isin(devc).to_numpy()
    g["key"] = [MolToInchiKey(m)[:14] for m in g["m"]]
    s = pd.read_csv(R / "e78_scores.csv")
    s = s[s["group"].isin(["P", "H_art"])].reset_index(drop=True)
    ms = [standardize(x) for x in s["smi"]]
    s["key"] = [MolToInchiKey(m)[:14] if m is not None else None for m in ms]
    s["smi_c"] = [__import__("rdkit.Chem", fromlist=["x"]).MolToSmiles(m) if m is not None else None for m in ms]
    s = s[s["key"].notna()].reset_index(drop=True)
    art = (s["group"] == "H_art").to_numpy().astype(int)
    train_keys = set(g.loc[indev, "key"])
    pool_keys_nondev = set(g.loc[~indev, "key"])
    all_pool = set(g["key"])
    s["in_train"] = s["key"].isin(train_keys)
    s["in_pool_nondev"] = s["key"].isin(pool_keys_nondev)
    s["not_in_pool"] = ~s["key"].isin(all_pool)
    print(f"E102 pool (unique structures): dev (training) {int(indev.sum())} [P {int((indev & (y == 0)).sum())}, H_art {int((indev & (y == 1)).sum())}], non-dev {int((~indev).sum())}")
    print(f"e78_scores test rows: P {int((art == 0).sum())}, H_art {int(art.sum())}")
    for g_ in ("P", "H_art"):
        m = (s["group"] == g_).to_numpy()
        print(f"   {g_}: in the training set {int((s['in_train'] & m).sum())}, in the non-dev pool {int((s['in_pool_nondev'] & m).sum())}, not in the pool at all {int((s['not_in_pool'] & m).sum())} (of {int(m.sum())})")
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(np.log1p(counts_fp(list(g.loc[indev, "smi"]))), y[indev])
    sc = clf.decision_function(np.log1p(counts_fp(list(s["smi_c"]))))
    ov = s["in_train"].to_numpy()
    a_all, a_non, a_in = auc(art, sc), auc(art[~ov], sc[~ov]), (auc(art[ov], sc[ov]) if ov.sum() > 10 else float("nan"))
    print(f"\nAUC (artefact model, H_art positive): all test rows {a_all:.3f} (E102: 0.602); rows not in the training set {a_non:.3f} (n {int((~ov).sum())}); rows in the training set {a_in:.3f} (n {int(ov.sum())})")
    L = int(ov.sum()) >= 10 and (a_all - a_non) >= 0.015
    print("\n== PRE-DECLARED READING (E110), descriptive; nothing adopted ==")
    print(f"   hypothesis L (train/test overlap inflated the E102 part-4 AUC): {L}  (overlap {int(ov.sum())} rows; AUC drop {a_all - a_non:+.3f})")
    s[["group", "key", "in_train", "in_pool_nondev", "not_in_pool"]].to_csv(R / "e110_overlap_table.csv", index=False)


if __name__ == "__main__":
    main()
