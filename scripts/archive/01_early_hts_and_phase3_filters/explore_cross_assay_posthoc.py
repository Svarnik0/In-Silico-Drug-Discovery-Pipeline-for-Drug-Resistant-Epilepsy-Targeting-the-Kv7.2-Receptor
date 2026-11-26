#!/usr/bin/env python
"""
EXPLORATORY and POST HOC (declared as such in E32 before the run): the pre-declared cross-assay check found nothing, so this looks at each assay on its own.
For each of the 8 assays of data/processed/cross_assay_aids.csv (roles unrelated / kcnq_family) and for dev flux-confirmed positives only, it prints the share
of compounds active in that assay, in three comparisons: positives vs negatives, patch-clamp passers vs failers, thiocarbonyl positives vs other positives.
24 tests are run, so a finding needs p < 0.05/24 = 0.002 (Bonferroni); anything else is a hint at most. Nothing here is a gate or a training signal.
Usage: python scripts/explore_cross_assay_posthoc.py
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


def rate(mask, act):
    n = int(mask.sum())
    return f"{int(act[mask].sum())}/{n} ({100 * act[mask].mean():.1f}%)" if n else "0/0"


def pval(a_mask, b_mask, act):
    t = [[int(act[a_mask].sum()), int((~act[a_mask]).sum())], [int(act[b_mask].sum()), int((~act[b_mask]).sum())]]
    return fisher_exact(t)[1] if min(a_mask.sum(), b_mask.sum()) else float("nan")


def main():
    ensure_directories()
    P = DIRS["processed"]
    roles = pd.read_csv(P / "cross_assay_aids.csv")
    use = roles[roles["role"].astype(str).isin(["unrelated", "kcnq_family"])]
    sp = pd.read_csv(P / "hts_split.csv")
    sp = sp[sp["split"] == "dev"].reset_index(drop=True)  # dev only
    cids = sp["cid"].astype(int).to_numpy()
    lab = sp["label"].to_numpy() == 1
    c26 = sp["conf_2603"].astype(str).str.lower().to_numpy()
    thio = np.array([bool(m is not None and m.HasSubstructMatch(THIO)) for m in (Chem.MolFromSmiles(s) for s in sp["smiles_std"])])
    session = make_session("kcnq2-pipeline/1.0")
    rows = []
    for aid, role in zip(use["aid"], use["role"]):
        act = np.isin(cids, list(set(cid_list(session, int(aid), "active"))))
        for name, a, b in (("positives vs negatives", lab, ~lab),
                           ("patch-clamp passers vs failers (positives)", lab & (c26 == "active"), lab & (c26 == "inactive")),
                           ("thiocarbonyl vs other (positives)", lab & thio, lab & ~thio)):
            rows.append({"aid": aid, "role": role, "comparison": name, "group_a": rate(a, act), "group_b": rate(b, act), "p": pval(a, b, act)})
    t = pd.DataFrame(rows)
    t["bonferroni_hit"] = t["p"] < 0.05 / max(len(t), 1)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    t.to_csv(DIRS["reports"] / "cross_assay_posthoc.csv", index=False)
    print(f"\n{len(t)} tests, Bonferroni threshold p < {0.05 / len(t):.4f}; hits: {int(t['bonferroni_hit'].sum())}. EXPLORATORY: no gate, no training use.")


if __name__ == "__main__":
    main()
