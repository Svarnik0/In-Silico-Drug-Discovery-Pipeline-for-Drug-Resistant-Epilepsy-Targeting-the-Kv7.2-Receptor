#!/usr/bin/env python
"""
E166 (declared in docs/experiment_log.md BEFORE it is run): overlap and novelty audit of the new paper compounds (2026-11-21 amendment 2: also reports\\e171_wang_grtx_rows.csv (Wang 2024 compound 1025c; GRT-X is grey and dropped) and reports\\e172_knopp_patent_rows.csv (Knopp US9481653, 101 ACTIVE rows; the 44 +/- rows are grey and dropped; EVALUATION-ONLY locked-set candidates, never trained on: the Knopp rows are not read by the training scripts E168-E170, which merge only the e166/e167 CSVs); reports\\e166_new_paper_compounds.csv AND, by the 2026-11-21 amendment, reports\\e167_new_paper_compounds_2.csv: Bock 2019, Yang 2018, HN37, Ostacolo 2020; grey rows dropped; QI2011 pyrazolo[1,5-a]pyrimidin-7(4H)-ones 25 rows, ZHANG2025 benzothiazoles 7, SCR2682 1) before any of them is used for anything.
Method (as E133/E152/E156): InChIKey block 1 (key14) of every row; checked against (i) dev HTS structures (hts_split.csv, split == dev), (ii) the ChEMBL literature positives of E112d (the W training rows), (iii) the compounds of the three patent evaluation families (Icagen via bindingdb_candidates, Angelini files; Biohaven is not loaded here and is checked in the follow-up if any row is retained). Also the maximum Morgan (r = 2, 2048 bits) Tanimoto of each new compound to the ChEMBL positives and to the patent-set compounds.
Reading (fixed now): NEW = key not in dev, the ChEMBL positives, or the hand-extracted literature files. A compound is GUARDED if its maximum Tanimoto to a patent-set compound is >= 0.70 (the E116 rule; such rows would be removed from any training use). Reported: counts per source of ACTIVE / INACTIVE rows that are NEW and not GUARDED (the usable rows), and the nearest ChEMBL-positive similarity distribution. No gate: this is an audit; the use of the rows (training arm, pre-registered weight test, or evaluation only) needs its own declaration.
Predictions: QI2011 compounds NEW ~85 % (QO-58 itself may be in ChEMBL); ZHANG2025 NEW ~90 % (2025 paper, maybe not yet in ChEMBL; ML-213 not included here); SCR2682 NEW ~60 %; GUARDED rows 0 ~80 %.
Usage: python scripts\\e166_new_source_audit.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

from common import DIRS, ensure_directories
from e133_overlap_audit import key14

RDLogger.DisableLog("rdApp.*")


def fp(s):
    m = Chem.MolFromSmiles(s)
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None


def maxsim(f, fps):
    return max(DataStructs.BulkTanimotoSimilarity(f, fps)) if fps else float("nan")


def main():
    from chembl_variant_eval import FILES, load_smiles
    from icagen_eval import PASSED, col
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    new = pd.concat([pd.read_csv(R / f, dtype=str, keep_default_na=False)
                     for f in ("e166_new_paper_compounds.csv", "e167_new_paper_compounds_2.csv", "e171_wang_grtx_rows.csv", "e172_knopp_patent_rows.csv")], ignore_index=True)
    new = new[new["label"].isin(["A", "I"])].reset_index(drop=True)  # grey X rows are excluded by the declared rules
    LITFILES = ["e75_compounds.csv", "e75b_ml213_compounds.csv", "e75c_hernandez_compounds.csv", "e77a_liu_compounds.csv",
                "e77b_amato_compounds.csv", "e81_musella_compounds.csv", "e112b_trainable.csv"]
    litkeys = set()
    for f in LITFILES:
        p = R / f
        if p.exists():
            t = pd.read_csv(p, dtype=str, keep_default_na=False)
            c = "smiles" if "smiles" in t.columns else None
            if c:
                litkeys |= {k for k in (key14(x) for x in t[c] if x) if k}
    print(f"hand-extracted literature keys: {len(litkeys)}")
    sp = pd.read_csv(P_ / "hts_split.csv")
    devkeys = {k for k in (key14(s) for s in sp.loc[sp["split"] == "dev", "smiles_std"].dropna().unique()) if k}
    chem = list(pd.read_csv(R / "e112d_robust_rows_d_chembl.csv")["smiles"].dropna().unique())
    chkeys = {k for k in (key14(s) for s in chem) if k}
    chfp = [f for f in (fp(s) for s in chem) if f is not None]
    c_ = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src_, smi_ = col(c_, "source"), col(c_, "smiles", "bindingdb_smiles", "smiles_std")
    c_ = c_[c_[src_].isin(PASSED)]
    pat = list(c_[smi_].dropna().unique())
    for n_, f in FILES.items():
        pat += list(load_smiles(R / f))
    patfp = [f for f in (fp(s) for s in pat) if f is not None]
    print(f"dev blocks {len(devkeys)}; ChEMBL positives {len(chem)}; patent-set compounds {len(patfp)}")
    rows = []
    for _, r in new.iterrows():
        k = key14(r["smiles"])
        f = fp(r["smiles"])
        rows.append(dict(source=r["source"], compound=r["compound"], label=r["label"], key=k,
                         in_dev=k in devkeys, in_chembl=k in chkeys, in_lit=k in litkeys,
                         max_sim_chembl=maxsim(f, chfp), max_sim_patent=maxsim(f, patfp)))
    d = pd.DataFrame(rows)
    d["new"] = ~d["in_dev"] & ~d["in_chembl"] & ~d["in_lit"]
    d["guarded"] = d["max_sim_patent"] >= 0.70
    d["usable"] = d["new"] & ~d["guarded"]
    d.to_csv(R / "e166_audit_rows.csv", index=False)
    print(d.groupby(["source", "label"]).agg(rows=("key", "size"), in_dev=("in_dev", "sum"), in_chembl=("in_chembl", "sum"), in_lit=("in_lit", "sum"),
                                              guarded=("guarded", "sum"), usable=("usable", "sum")).to_string())
    print("\nmax Tanimoto to ChEMBL positives, quartiles per source:")
    print(d.groupby("source")["max_sim_chembl"].describe()[["min", "25%", "50%", "75%", "max"]].round(2).to_string())
    print("\nmax Tanimoto to patent-set compounds, quartiles per source:")
    print(d.groupby("source")["max_sim_patent"].describe()[["min", "25%", "50%", "75%", "max"]].round(2).to_string())
    kn = d[(d["source"] == "KNOPP_US9481653") & (d["label"] == "A")]
    if len(kn):
        from company_eval import butina
        sm_ = [r["smiles"] for _, r in new.iterrows() if r["source"] == "KNOPP_US9481653" and r["label"] == "A"]
        labk = butina(sm_, 0.60)[0]
        print(f"\nKNOPP locked-set candidates (ACTIVE rows): {len(kn)}; new to dev/ChEMBL/literature and not patent-guarded: {int(kn['usable'].sum())}; in dev {int(kn['in_dev'].sum())}, in ChEMBL {int(kn['in_chembl'].sum())}, in literature files {int(kn['in_lit'].sum())}; groups (Butina 0.60) among the usable ones: {len(set(labk[i] for i, u in enumerate(kn['usable'].tolist()) if u))}")
    print(f"\nusable (NEW and not GUARDED): {int(d['usable'].sum())} of {len(d)} (ACTIVE {int((d['usable'] & (d['label'] == 'A')).sum())}, INACTIVE {int((d['usable'] & (d['label'] == 'I')).sum())})")


if __name__ == "__main__":
    main()
