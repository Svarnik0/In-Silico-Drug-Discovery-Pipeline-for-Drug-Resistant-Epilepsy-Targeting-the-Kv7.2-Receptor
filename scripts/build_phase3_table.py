#!/usr/bin/env python
"""
Merge everything Phase 3 produced into ONE table per compound (E28). No combined score and no exclusion: compounds stay in C2 order and every filter
is a column the reader can see. A summary counts the flags.

Inputs (by compound id `cid`; any file that does not exist is skipped):
  reports/top_candidates.csv        C2 score, tier         (make_candidate_table.py)
  reports/library_admet.csv         BBB (bbb_own_p, bbb_votes), CYP (cyp*_p, cyp_n_inhib)   (predict_admet.py)
  reports/library_safety.csv        P-gp/BCRP/hERG/DILI    (predict_safety.py)
  reports/library_practical.csv     SA score, PAINS, Brenk (practical_filters.py)
  reports/library_availability.csv  availability           (check_availability.py)
Output: reports/phase3_table.csv, with these readable columns first:
  rank, cid, smiles, score_C2, tier, bbb_caution (not 2/2), herg_flag, dili_flag, efflux_votes, cyp_n_inhib, sa_class, pains, avail_status, n_flags.
n_flags counts (amended in E29 after the real results were seen; E35 added the last item): tier LESS_RELIABLE, hERG, P-gp (BOTH PGP and ABCB1 models flag), SA CAUTION/FAIL, PAINS alert,
and cross_active_1511 = MEASURED active in PubChem AID 1511 (a potentiator-mode thallium-flux assay on hERG; data/processed/hts_cross_labels.csv from cross_activity_model.py).
That last flag exists only for compounds that are in the HTS library (the HTS top-500 run); in a --tag new run it is not available and not counted. AID 2648 (KCNQ1 potentiators) is shown, not counted.
Shown but NOT counted, each for a stated reason: BBB (failed its anti-seizure-drug validation, E27), DILI (failed its validation and flags 84 % of the library, E28),
ABCG2 (91 % positive training set, flags 84 % of the library: the 0.5 cut-off carries no information), CYP (in-vitro screening inhibition, 38 % of marketed
anti-seizure drugs flagged, E27), availability (PubChem vendor check not yet verified, E28), flux_artefact_risk (thiocarbonyl compounds, see E24; a project note).
Usage: python scripts/build_phase3_table.py            (the HTS top-500 run)
       python scripts/build_phase3_table.py --tag new     (a new library: reads reports/new_candidates.csv, library_admet_new.csv, library_safety_new.csv,
                                                          library_practical_new.csv; writes reports/phase3_table_new.csv)
"""
from __future__ import annotations

import pandas as pd
from rdkit import Chem, RDLogger

from common import DIRS, PROJECT_DIR

RDLogger.DisableLog("rdApp.*")
THIOCARBONYL = Chem.MolFromSmarts("[#6]=[SX1]")

R = PROJECT_DIR / "reports"


def load(name, cols=None):
    p = R / name
    if not p.exists():
        print(f"skipping {name} (not found)")
        return None
    d = pd.read_csv(p)
    d["cid"] = d["cid"].astype(str)
    return d if cols is None else d[["cid"] + [c for c in cols if c in d.columns]]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    base = load("new_candidates.csv" if a.tag == "new" else f"top_candidates{sfx}.csv")
    if base is None:
        raise SystemExit("reports/top_candidates.csv missing: run make_candidate_table.py first.")
    t = base
    names = ["library_admet", "library_safety", "library_practical"] + ([] if a.tag == "new" else ["library_availability"])
    for name, cols in ((f"{n_}{sfx}.csv", None) for n_ in names):
        d = load(name, cols)
        if d is None:
            continue
        keep = ["cid"] + [c for c in d.columns if c not in t.columns]
        t = t.merge(d[keep], on="cid", how="left", validate="one_to_one")
    f = pd.DataFrame(index=t.index)
    f["tier_flag"] = t["tier"].eq("LESS_RELIABLE")
    info = pd.DataFrame(index=t.index)          # shown, not counted
    if "bbb_votes" in t:
        t["bbb_caution"] = t["bbb_votes"].apply(lambda v: str(v).split("/")[0] != str(v).split("/")[1])
        info["bbb_caution"] = t["bbb_caution"]
    if "dili_flag" in t:
        info["dili_flag"] = t["dili_flag"].astype(bool)
    if "abcg2_flag" in t:
        info["abcg2_flag"] = t["abcg2_flag"].astype(bool)
    if "avail_status" in t:
        info["not_found"] = t["avail_status"].eq("NOT_FOUND")
    t["flux_artefact_risk"] = [bool(m is not None and m.HasSubstructMatch(THIOCARBONYL)) for m in (Chem.MolFromSmiles(s) for s in t["smiles"])]
    info["flux_artefact_risk"] = t["flux_artefact_risk"]
    if "herg_flag" in t:
        f["herg_flag"] = t["herg_flag"].astype(bool)
    pg = [c for c in ("pgp_flag", "abcb1_flag") if c in t]
    if pg:
        t["pgp_both"] = t[pg].astype(bool).all(axis=1)
        f["pgp_both"] = t["pgp_both"]
    if "sa_class" in t:
        f["sa"] = t["sa_class"].isin(["CAUTION", "FAIL"])
    if "pains" in t:
        f["pains_alert"] = t["pains"].fillna("").astype(str).ne("")
    xl = DIRS["processed"] / "hts_cross_labels.csv"
    if a.tag != "new" and xl.exists():                      # E35: measured cross-activity, only for compounds that are in the HTS library
        lab = pd.read_csv(xl)
        lab["cid"] = lab["cid"].astype(str)
        m = t[["cid"]].merge(lab, on="cid", how="left")
        f["cross_active_1511"] = m["act_1511"].fillna(False).astype(bool).to_numpy()
        info["cross_active_2648"] = m["act_2648"].fillna(False).astype(bool).to_numpy()
        t["cross_active_1511"] = f["cross_active_1511"]
        t["cross_active_2648"] = info["cross_active_2648"]
    elif a.tag != "new":
        print("hts_cross_labels.csv not found: run cross_activity_model.py first; cross_active_1511 is NOT counted in this table.")
    t["n_flags"] = f.sum(axis=1)
    first = [c for c in ["rank", "cid", "smiles", "score_C2", "tier", "herg_flag", "pgp_both", "sa_class", "pains", "n_flags", "flux_artefact_risk",
                         "cross_active_1511", "cross_active_2648", "bbb_caution", "dili_flag", "abcg2_flag", "efflux_votes", "cyp_n_inhib", "avail_status"] if c in t.columns]
    t = t[first + [c for c in t.columns if c not in first]].sort_values("rank")
    t.to_csv(R / f"phase3_table{sfx}.csv", index=False)
    print(f"{len(t)} compounds. COUNTED flags: " + ", ".join(f"{c}={int(f[c].sum())}" for c in f.columns))
    print("Shown, not counted: " + ", ".join(f"{c}={int(info[c].sum())}" for c in info.columns))
    print("n_flags distribution:", t["n_flags"].value_counts().sort_index().to_dict())
    print(t[first].head(15).to_string(index=False))
    print("\nNo compound is removed. Read the flags, then declare a shortlist rule in the log BEFORE applying it.")
    print(f"Saved reports/phase3_table{sfx}.csv")


if __name__ == "__main__":
    main()
