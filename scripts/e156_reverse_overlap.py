#!/usr/bin/env python
"""
E156 (declared in docs/experiment_log.md BEFORE it is run): frozen-role review of arm W, item (ii): do the evaluation sets that W must not train on (Icagen, the four Angelini files, Biohaven) overlap the ChEMBL literature positives that W (and L2) train on? E152 checked the reverse direction (these sets vs dev HTS). E116 already removed literature rows with Morgan-2 Tanimoto >= 0.70 to these sets (pat_fp = Icagen + Angelini + Biohaven) and drew its MEDCHEM negatives at < 0.50 to them, so the check is expected to be clean BY CONSTRUCTION; this script verifies it independently and reports how close the nearest literature row gets.
Data: the 238 literature positives of E116 (reports/e116_rows_e116_chembl.csv, column smiles); Icagen (reports/bindingdb_candidates.csv, PASSED sources, new_positive), Angelini s2/s3/s5a/s5b (chembl_variant_eval.FILES), Biohaven (reports/e54_s4_parsed_novel.csv, else e54_s4_parsed.csv with ec50_uM <= 1).
For each set: rows sharing an InChIKey block-1 with a literature row (key14 of E133); rows with maximum Morgan-2 Tanimoto >= 0.70 to any literature row (E112c's guard); descriptive: median max similarity and the share >= 0.50.
Gate (fixed now): a set is MATERIAL if >= 5 rows AND >= 3 % of its rows share a block OR have max similarity >= 0.70 with a literature row; otherwise CLEAN. Reading: ALL CLEAN (W can be evaluated on every set; the role-freeze rules still apply: Angelini once per variant, Biohaven descriptive, patent positives never trained on) / MATERIAL in <sets> (W cannot be evaluated on that set; the overlapping rows must be removed from training or from the set, separately declared).
Predictions: ALL CLEAN ~95 % (by construction); a MATERIAL result would mean the E116 guard used different set versions from these files.
Usage: python scripts\\e156_reverse_overlap.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")
MIN_ROWS, MIN_SHARE, SIM = 5, 0.03, 0.70


def material(n_rows, n_hit):
    return bool(n_hit >= MIN_ROWS and n_rows > 0 and n_hit / n_rows >= MIN_SHARE)


def main():
    from chembl_variant_eval import FILES, load_smiles
    from common import DIRS, ensure_directories
    from e133_overlap_audit import key14
    from icagen_eval import MG, PASSED, col
    ensure_directories()
    R = DIRS["reports"]
    lit = [s for s in pd.read_csv(R / "e116_rows_e116_chembl.csv")["smiles"].dropna() if Chem.MolFromSmiles(s) is not None]
    litkeys = {k for k in (key14(s) for s in lit) if k}
    litfp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in lit]
    print(f"literature positives (W/L2 training rows): {len(lit)}; distinct blocks {len(litkeys)}")
    sets = {}
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    sets["Icagen"] = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        if len(lst) >= 5:
            sets[f"Angelini {n_}"] = list(lst)
    bp = R / "e54_s4_parsed_novel.csv"
    if bp.exists():
        sets["Biohaven"] = list(load_smiles(bp))
    else:
        d = pd.read_csv(R / "e54_s4_parsed.csv", dtype=str, keep_default_na=False)
        d = d[pd.to_numeric(d["ec50_uM"], errors="coerce") <= 1.0]
        sets["Biohaven"] = [s for s in d["smiles"] if Chem.MolFromSmiles(s) is not None]
    mat, rows = [], []
    print(f"\n{'set':16s} {'rows':>5s} {'same block':>10s} {'sim>=0.70':>9s} {'either':>7s} {'median max sim':>14s} {'sim>=0.50':>9s}  reading")
    for name, smis in sets.items():
        mx, kb = [], []
        for s in smis:
            m = Chem.MolFromSmiles(s)
            mx.append(max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m), litfp)))
            k = key14(s)
            kb.append(bool(k and k in litkeys))
        mx, kb = np.array(mx), np.array(kb)
        hit = kb | (mx >= SIM)
        m_ = material(len(smis), int(hit.sum()))
        if m_:
            mat.append(name)
        print(f"{name:16s} {len(smis):5d} {int(kb.sum()):10d} {int((mx >= SIM).sum()):9d} {int(hit.sum()):7d} {np.median(mx):14.2f} {int((mx >= 0.5).sum()):9d}  {'MATERIAL' if m_ else 'CLEAN'}")
        rows += [dict(set=name, smiles=s, max_sim=float(x), same_block=bool(b)) for s, x, b in zip(smis, mx, kb) if b or x >= SIM]
    pd.DataFrame(rows, columns=["set", "smiles", "max_sim", "same_block"]).to_csv(R / "e156_reverse_overlap_rows.csv", index=False)
    print(f"\nREADING (as declared): {'ALL CLEAN' if not mat else 'MATERIAL in: ' + ', '.join(mat)}")
    print("overlapping rows (if any) written to reports/e156_reverse_overlap_rows.csv")


if __name__ == "__main__":
    main()
