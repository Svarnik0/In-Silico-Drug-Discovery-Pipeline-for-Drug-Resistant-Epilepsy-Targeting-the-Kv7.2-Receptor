#!/usr/bin/env python
"""
E152 (declared in docs/experiment_log.md BEFORE it is run): structure-key overlap audit of the remaining evaluation sets against the dev HTS structures (BAG8/C2/GF training data). E133 audited the E78 groups and E128c only; Icagen, the four Angelini files and the 238 ChEMBL positives were never audited by InChIKey block.
Method (as E133): dev keys = InChIKey first block (14 characters) of every dev row of hts_split.csv (smiles_std); each set's compounds are standardised and keyed the same way (key14 from e133_overlap_audit). Sets: Icagen (reports/bindingdb_candidates.csv, PASSED sources, new_positive, as E143), Angelini s2, s3, s5a, s5b (chembl_variant_eval.FILES, load_smiles), ChEMBL positives (reports/e112d_robust_rows_d_chembl.csv, column smiles).
Gate (fixed now, same as E133): a set is MATERIAL if >= 5 rows AND >= 3 % of its rows share a block with dev; otherwise CLEAN. Reading: ALL CLEAN / MATERIAL in: <sets>.
Descriptive: the rows of the E140 'group 17' (column group == 17 in the e112d rows; the single-compound retigabine-site group of E140): is its block in dev? Overlapping rows are written to reports/e152_overlap_rows.csv (set, smiles, key).
Predictions: Icagen MATERIAL ~15 %; any Angelini file MATERIAL ~15 %; ChEMBL positives MATERIAL ~25 % (MLSMR holds known bioactives); group 17 compound in dev ~30 %.
If a set is MATERIAL: a follow-up (separate declaration) restates the numbers that used it without the overlapping rows. Nothing is adopted or restated by this script.
Usage: python scripts\\e152_overlap_audit_sets.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem

from common import DIRS, ensure_directories
from e133_overlap_audit import key14

MIN_ROWS, MIN_SHARE = 5, 0.03


def material(n_rows, n_overlap):
    return bool(n_overlap >= MIN_ROWS and n_rows > 0 and n_overlap / n_rows >= MIN_SHARE)


def main():
    from chembl_variant_eval import FILES, load_smiles
    from icagen_eval import PASSED, col
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    sp = pd.read_csv(P_ / "hts_split.csv")
    devkeys = {k for k in (key14(s) for s in sp.loc[sp["split"] == "dev", "smiles_std"].dropna().unique()) if k}
    print(f"dev structures: {len(devkeys)} distinct blocks")
    sets = {}
    c_ = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src_, smi_ = col(c_, "source"), col(c_, "smiles", "bindingdb_smiles", "smiles_std")
    c_ = c_[c_[src_].isin(PASSED)]
    if "new_positive" in c_.columns:
        c_ = c_[c_["new_positive"].str.lower().isin(["true", "1", "yes"])]
    sets["Icagen"] = list(c_[c_[smi_].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi_].drop_duplicates())
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        if len(lst) >= 5:
            sets[f"Angelini {n_}"] = list(lst)
    rows = pd.read_csv(R / "e112d_robust_rows_d_chembl.csv")
    sets["ChEMBL positives"] = list(rows["smiles"].dropna().unique())
    out, mat = [], []
    print(f"\n{'set':20s} {'rows':>6s} {'keyed':>6s} {'in dev':>7s} {'share':>7s}  reading")
    for name, smis in sets.items():
        keys = [key14(s) for s in smis]
        ok = [(s, k) for s, k in zip(smis, keys) if k]
        ov = [(s, k) for s, k in ok if k in devkeys]
        m = material(len(ok), len(ov))
        if m:
            mat.append(name)
        print(f"{name:20s} {len(smis):6d} {len(ok):6d} {len(ov):7d} {100 * len(ov) / max(1, len(ok)):6.1f}%  {'MATERIAL' if m else 'CLEAN'}")
        out += [dict(set=name, smiles=s, key=k) for s, k in ov]
    pd.DataFrame(out, columns=["set", "smiles", "key"]).to_csv(R / "e152_overlap_rows.csv", index=False)
    g17 = rows[rows["group"] == 17]
    print(f"\nE140 group 17 (column group == 17): {len(g17)} row(s)")
    for s in g17["smiles"]:
        k = key14(s)
        print(f"   {s}  block {k}  in dev: {k in devkeys if k else 'unkeyable'}")
    print(f"\nREADING (as declared): {'ALL CLEAN' if not mat else 'MATERIAL in: ' + ', '.join(mat)}")
    print("overlapping rows written to reports/e152_overlap_rows.csv")


if __name__ == "__main__":
    main()
