#!/usr/bin/env python
"""
Step 2b of the quality plan (E32): for every HTS compound, how often was it active in the OTHER flux assays? Reads the roles you assigned in
data/processed/cross_assay_aids.csv (columns aid, role; roles: unrelated | kcnq_family | ignore), downloads the active/inactive CID lists
(cached in data/raw/pubchem/) and writes data/processed/hts_cross_assay.csv:
    cid, tested_unrel, active_unrel, tested_kcnq, active_kcnq, promisc_unrel (active/tested, NaN if tested < 3), artefact_flag (active in >= 2 unrelated assays)
It then prints a built-in sanity check (descriptive, no gate): among flux-confirmed DEV positives, the artefact_flag rate in
  - positives that PASSED patch clamp (AID 2603 active) vs FAILED it (2603 inactive): the idea predicts a LOWER rate in the passers;
  - thiocarbonyl positives (the E24 sulfur class) vs other positives.
Nothing here is used to delete a compound: step 3 turns it into a training weight or feature and tests it on the gold set.

Usage: python scripts/fetch_cross_assay.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact

from common import DIRS, ensure_directories, make_session
from download_pubchem_hts import cid_list

RDLogger.DisableLog("rdApp.*")
MIN_TESTED, ARTEFACT_N = 3, 2
THIO = Chem.MolFromSmarts("[#6]=[SX1]")


def get_lists(session, aid):
    return set(cid_list(session, aid, "active")), set(cid_list(session, aid, "inactive"))


def compare(name_a, a, name_b, b, col="artefact_flag"):
    a, b = a[col].astype(bool), b[col].astype(bool)
    if len(a) < 3 or len(b) < 3:
        print(f"  {name_a} (n={len(a)}) vs {name_b} (n={len(b)}): too few to compare")
        return
    p = fisher_exact([[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]])[1]
    print(f"  {col}: {name_a} {int(a.sum())}/{len(a)} ({100 * a.mean():.0f} %) vs {name_b} {int(b.sum())}/{len(b)} ({100 * b.mean():.0f} %), Fisher p = {p:.3f}")


def main():
    ensure_directories()
    P = DIRS["processed"]
    roles = pd.read_csv(P / "cross_assay_aids.csv")
    roles["role"] = roles["role"].astype(str).str.strip().str.lower()
    use = roles[roles["role"].isin(["unrelated", "kcnq_family"])]
    if use.empty:
        raise SystemExit("No assay has a role yet: fill the 'role' column of data/processed/cross_assay_aids.csv (unrelated | kcnq_family | ignore).")
    sp = pd.read_csv(P / "hts_split.csv")
    cids = sp["cid"].astype(int).to_numpy()
    session = make_session("kcnq2-pipeline/1.0")
    cnt = {r: {"tested": np.zeros(len(sp), int), "active": np.zeros(len(sp), int)} for r in ("unrelated", "kcnq_family")}
    for aid, role in zip(use["aid"], use["role"]):
        act, ina = get_lists(session, int(aid))
        a, t = np.isin(cids, list(act)), np.isin(cids, list(act | ina))
        cnt[role]["tested"] += t
        cnt[role]["active"] += a
        print(f"  AID {aid} ({role}): {int(t.sum())} of our compounds tested, {int(a.sum())} active")
    out = pd.DataFrame({"cid": cids, "tested_unrel": cnt["unrelated"]["tested"], "active_unrel": cnt["unrelated"]["active"],
                        "tested_kcnq": cnt["kcnq_family"]["tested"], "active_kcnq": cnt["kcnq_family"]["active"]})
    out["promisc_unrel"] = np.where(out["tested_unrel"] >= MIN_TESTED, out["active_unrel"] / np.maximum(out["tested_unrel"], 1), np.nan)
    out["artefact_flag"] = (out["active_unrel"] >= ARTEFACT_N)
    out.to_csv(P / "hts_cross_assay.csv", index=False)
    print(f"\nSaved data/processed/hts_cross_assay.csv. Coverage: {int((out['tested_unrel'] >= MIN_TESTED).sum())} of {len(out)} compounds were tested in >= {MIN_TESTED} unrelated assays.")

    t = sp.assign(cid=sp["cid"].astype(int)).merge(out, on="cid")
    t = t[t["split"] == "dev"].copy()  # dev rows only: locked rows are never used to judge anything new
    t["conf_2603"] = t["conf_2603"].astype(str).str.lower()
    pos, neg = t[t["label"] == 1], t[t["label"] == 0]
    print("\n== Sanity check (descriptive) ==")
    print(f"  artefact_flag rate: flux-confirmed positives {100 * pos['artefact_flag'].mean():.1f} % vs negatives {100 * neg['artefact_flag'].mean():.1f} %")
    compare("positives, patch-clamp ACTIVE", pos[pos["conf_2603"] == "active"], "positives, patch-clamp INACTIVE", pos[pos["conf_2603"] == "inactive"])
    thio = np.array([bool(m is not None and m.HasSubstructMatch(THIO)) for m in (Chem.MolFromSmiles(s) for s in pos["smiles_std"])])
    compare("thiocarbonyl positives", pos[thio], "other positives", pos[~thio])
    print("\nIf the idea holds, patch-clamp passers have a LOWER artefact rate and the thiocarbonyl class a HIGHER one. If neither shows up, "
          "the cross-assay signal is not telling us what we hoped and step 3 will say so.")


if __name__ == "__main__":
    main()
