#!/usr/bin/env python
"""
E40 (exploratory, declared in the log first): are the cross-active HTS positives (active in AID 1511 or 2648) KCNQ-independent flux enhancers or channel-dependent?
Uses counter-screen and validation assays from the AID list: 493006 (parental CHO cells, KCNQ1-potentiator counter screen), 1839 (hERG 'protect from block' counter screen),
493007 (KCNQ1 potentiator validation), 1835 (hERG 'protect from block' confirmation), 493009 (KCNQ1 hits re-tested on KCNQ2). Dev positives only.
For each assay and group: tested, active, share active among tested, Fisher p (cross-active vs not). Declared reading: >= 50 % of tested cross-active positives active in a counter screen
(493006, 1839) = mostly KCNQ-independent; <= 20 % = mostly channel-dependent; otherwise mixed; < 30 tested cross-active positives = descriptive only.
Usage: python scripts/explore_counterscreens.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact

from common import DIRS, ensure_directories, make_session
from download_pubchem_hts import cid_list

RDLogger.DisableLog("rdApp.*")
THIO = Chem.MolFromSmarts("[#6]=[SX1]")
ASSAYS = {493006: ("parental CHO, potentiator counter screen", True), 1839: ("hERG protect counter screen", True), 493007: ("KCNQ1 potentiator validation", False),
          1835: ("hERG protect confirmation", False), 493009: ("KCNQ1 hits re-tested on KCNQ2", False)}


def share(mask, tested, active):
    n_t = int((mask & tested).sum())
    n_a = int((mask & tested & active).sum())
    return n_t, n_a, (100 * n_a / n_t if n_t else float("nan"))


def main():
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    sp = pd.read_csv(P / "hts_split.csv")
    lab = pd.read_csv(P / "hts_cross_labels.csv")
    d = sp[sp["split"] == "dev"].assign(cid=lambda x: x["cid"].astype(int)).merge(lab, on="cid", how="left").reset_index(drop=True)
    pos = d["label"].to_numpy() == 1
    cross = (d["act_1511"].fillna(False) | d["act_2648"].fillna(False)).to_numpy().astype(bool)
    thio = np.array([bool(m is not None and m.HasSubstructMatch(THIO)) for m in (Chem.MolFromSmiles(s) for s in d["smiles_std"])])
    cids = d["cid"].to_numpy()
    session = make_session("kcnq2-pipeline/1.0")
    groups = {"cross-active positives": pos & cross, "other positives": pos & ~cross, "thiocarbonyl positives": pos & thio, "non-thiocarbonyl positives": pos & ~thio,
              "cross-active, no thiocarbonyl": pos & cross & ~thio, "negatives": ~pos}
    rows = []
    for aid, (name, counter) in ASSAYS.items():
        act = set(cid_list(session, aid, "active"))
        ina = set(cid_list(session, aid, "inactive"))
        a_, t_ = np.isin(cids, list(act)), np.isin(cids, list(act | ina))
        print(f"\nAID {aid} ({name}): {int(t_.sum())} dev compounds tested, {int(a_.sum())} active")
        for g, m in groups.items():
            n_t, n_a, pct = share(m, t_, a_)
            rows.append({"aid": aid, "assay": name, "group": g, "tested": n_t, "active": n_a, "pct_active_of_tested": round(pct, 1) if n_t else np.nan, "group_size": int(m.sum())})
            print(f"  {g:32s} tested {n_t:4d} of {int(m.sum()):5d}; active {n_a:4d} ({pct:5.1f} %)")
        c, o = groups["cross-active positives"], groups["other positives"]
        tab = [[int((c & t_ & a_).sum()), int((c & t_ & ~a_).sum())], [int((o & t_ & a_).sum()), int((o & t_ & ~a_).sum())]]
        if min(sum(tab[0]), sum(tab[1])) >= 3:
            print(f"  Fisher, cross-active vs other positives (tested only): p = {fisher_exact(tab)[1]:.4f}")
        n_t, n_a, pct = share(c, t_, a_)
        if counter:
            if n_t < 30:
                verdict = "descriptive only (fewer than 30 cross-active positives tested)"
            elif pct >= 50:
                verdict = "mostly KCNQ-independent flux enhancement (>= 50 %)"
            elif pct <= 20:
                verdict = "mostly channel-dependent (<= 20 %)"
            else:
                verdict = "mixed (20-50 %)"
            print(f"  DECLARED READING for cross-active positives: {pct:.1f} % active of {n_t} tested -> {verdict}")
    pd.DataFrame(rows).to_csv(R / "counterscreen_posthoc.csv", index=False)
    print("\nSaved reports/counterscreen_posthoc.csv. EXPLORATORY: coverage is part of the result (these assays tested follow-up sets); no gate, no training use.")


if __name__ == "__main__":
    main()
