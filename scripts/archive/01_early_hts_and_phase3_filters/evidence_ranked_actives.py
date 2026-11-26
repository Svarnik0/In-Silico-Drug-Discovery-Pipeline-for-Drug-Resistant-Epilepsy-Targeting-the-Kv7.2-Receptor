#!/usr/bin/env python
"""
E36: rank the HTS-confirmed KCNQ2 actives by the strength of their MEASURED evidence (no model score), and run the Phase 3 filters on them.
Universe: all flux-confirmed HTS positives (label == 1, dev + locked; labels are only listed, nothing is trained or evaluated).
Evidence tiers (frozen in the log):
  TIER 1  patch clamp (AID 2603) active and NOT active in AID 1511
  TIER 2  no patch-clamp result, inactive on W236L (AID 2558, pore-site dependent), and NOT active in AID 1511 or AID 2648
  TIER 3  not 1511-active, patch clamp not inactive, but not Tier 1 or 2
  TIER 4  patch clamp inactive, or active in AID 1511 (contradicted / cross-active)
Counted filter flags: hERG, P-gp (both models), SA CAUTION/FAIL, PAINS. Shown, not counted: BBB, DILI, ABCG2, CYP, AID 2648, thiocarbonyl.
Needs reports/../data/processed/hts_cross_labels.csv (cross_activity_model.py) and predict_admet.py, predict_safety.py, practical_filters.py in the scripts folder.
Usage: python scripts/evidence_ranked_actives.py            (add --no-predict to skip the filter predictors, e.g. for a quick look)
Output: reports/evidence_ranked_actives.csv
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
THIO = Chem.MolFromSmarts("[#6]=[SX1]")
HERE = next(p for p in Path(__file__).resolve().parents if (p / "common.py").exists())


def tier(r):
    pc, w, c1, c2 = r["pc"], r["w236"], r["act_1511"], r["act_2648"]
    if pc == "inactive" or c1:
        return 4
    if pc == "active":
        return 1
    if pc == "untested" and w == "inactive" and not c2:
        return 2
    return 3


def run_predictors(lib, R):
    jobs = (("predict_admet.py", R / "actives_admet.csv"), ("predict_safety.py", R / "actives_safety.csv"), ("practical_filters.py", R / "actives_practical.csv"))
    out = {}
    for script, o in jobs:
        cmd = [sys.executable, str(HERE / script), "--library", str(lib), "--out", str(o)]
        print("running:", " ".join(cmd[1:]))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  WARNING {script} failed; its flags will NOT be counted:\n  {r.stderr.strip()[-300:]}")
            continue
        out[script] = pd.read_csv(o)
        out[script]["cid"] = out[script]["cid"].astype(str)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-predict", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    sp = pd.read_csv(P / "hts_split.csv")
    lab = pd.read_csv(P / "hts_cross_labels.csv")
    pos = sp[sp["label"] == 1].assign(cid=lambda d: d["cid"].astype(int)).merge(lab, on="cid", how="left").reset_index(drop=True)
    for c in ("act_1511", "act_2648"):
        pos[c] = pos[c].fillna(False).astype(bool)
    pos["pc"] = pos["conf_2603"].astype(str).str.lower()
    pos["w236"] = pos["conf_2558"].astype(str).str.lower()
    pos["tier"] = pos.apply(tier, axis=1)
    pos["thiocarbonyl"] = [bool(m is not None and m.HasSubstructMatch(THIO)) for m in (Chem.MolFromSmiles(s) for s in pos["smiles_std"])]
    pos["smiles"] = pos["smiles_std"]
    pos["cid"] = pos["cid"].astype(str)
    print(f"{len(pos)} flux-confirmed positives (dev {int((pos['split'] == 'dev').sum())}, locked {int((pos['split'] == 'locked').sum())}; labels listed only)")
    print("Tiers:", pos["tier"].value_counts().sort_index().to_dict())

    t = pos
    if not a.no_predict:
        lib = R / "actives_input.csv"
        pos[["cid", "smiles"]].to_csv(lib, index=False)
        for df in run_predictors(lib, R).values():
            new = [c for c in df.columns if c not in ("cid", "smiles")]
            t = t.drop(columns=[c for c in new if c in t.columns])   # hts_split.csv has columns of its own with the same names (e.g. pains): the fresh predictor output wins
            t = t.merge(df[["cid"] + new], on="cid", how="left")
    f = pd.DataFrame(index=t.index)
    if "herg_flag" in t:
        f["herg_flag"] = t["herg_flag"].fillna(False).astype(bool)
    pg = [c for c in ("pgp_flag", "abcb1_flag") if c in t]
    if len(pg) == 2:
        t["pgp_both"] = t[pg].fillna(False).astype(bool).all(axis=1)
        f["pgp_both"] = t["pgp_both"]
    if "sa_class" in t:
        f["sa"] = t["sa_class"].isin(["CAUTION", "FAIL"])
    if "pains" in t:
        f["pains_alert"] = t["pains"].fillna("").astype(str).ne("")
    t["n_flags"] = f.sum(axis=1) if len(f.columns) else np.nan
    if "bbb_votes" in t:
        t["bbb_caution"] = t["bbb_votes"].apply(lambda v: isinstance(v, str) and "/" in v and v.split("/")[0] != v.split("/")[1])
    t["w236_order"] = t["w236"].map({"inactive": 0, "untested": 1, "active": 2}).fillna(1)
    t = t.sort_values(["tier", "n_flags", "thiocarbonyl", "w236_order", "cid"]).reset_index(drop=True)
    t.insert(0, "order", range(1, len(t) + 1))
    cols = [c for c in ["order", "tier", "cid", "smiles", "split", "pc", "w236", "act_1511", "act_2648", "thiocarbonyl", "n_flags", "herg_flag", "pgp_both", "sa_class", "pains",
                        "bbb_caution", "dili_flag", "abcg2_flag", "cyp_n_inhib"] if c in t.columns]
    t[cols + [c for c in t.columns if c not in cols and c not in ("smiles_std", "w236_order", "mol")]].to_csv(R / "evidence_ranked_actives.csv", index=False)

    print("\nCounted flags per tier (compounds with 0 flags / total):")
    for k in (1, 2, 3, 4):
        s = t[t["tier"] == k]
        print(f"  tier {k}: {int((s['n_flags'] == 0).sum())} / {len(s)}" + (f"; thiocarbonyl {int(s['thiocarbonyl'].sum())}; 2648-active {int(s['act_2648'].sum())}" if len(s) else ""))
    if len(f.columns):
        print("  flag counts over all positives:", {c: int(f[c].sum()) for c in f.columns})
    else:
        print("  no filter predictor output: flags NOT counted.")
    show = [c for c in ["order", "tier", "cid", "smiles", "pc", "w236", "act_2648", "thiocarbonyl", "n_flags"] if c in t.columns]
    print("\nBest-supported compounds (tiers 1-2 with no counted flag):")
    if t["n_flags"].isna().all():
        print("(no filter flags available: showing tiers 1-2 WITHOUT any filter applied)")
        best = t[t["tier"] <= 2]
    else:
        best = t[(t["tier"] <= 2) & (t["n_flags"] == 0)]
    print(best[show].head(40).to_string(index=False, max_colwidth=60))
    print(f"\n{len(best)} compounds. Saved reports/evidence_ranked_actives.csv. Tier 1/2 = best measured evidence in this data set, not proven selective drug candidates.")


if __name__ == "__main__":
    main()
