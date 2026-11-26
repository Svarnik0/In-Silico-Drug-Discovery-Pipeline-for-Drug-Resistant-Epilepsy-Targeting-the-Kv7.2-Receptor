#!/usr/bin/env python
"""
E111a (descriptive census, no gate): which known Kv7 opener chemotypes are present in the training data? Declared in docs/experiment_log.md BEFORE it is run. No model is trained or scored.
Chemotypes (SMARTS fixed in this script before any count was seen; reference SMILES are from memory and are NOT verified against PubChem: the script checks that each SMARTS matches its own reference compound and prints a warning if not):
  retigabine/flupirtine carbamates (aryl carbamate or amide NH with a para benzylamino group; the ortho-NH2 variant counted separately)
  ICA-27243 / ICA-069673 benzamides (N-(6-halo/alkyl-pyridin-3-yl) or N-(2-halo/alkyl-pyrimidin-5-yl) benzamides)
  ML213-type amides (N-aryl cycloalkyl carboxamide, broad; N-aryl norbornane carboxamide, strict)
  acrylamides (N-(1-arylethyl) cinnamamide; broad: N-alkyl cinnamamide)
  BMS-204352-type 3-aryl-3-substituted oxindoles
  fenamates and diclofenac-type diarylamines with an ortho acid
  QO-58-type pyrazolo[1,5-a]pyrimidin-7(4H)-ones
  the 2-sulfonylpyrimidine series from the screen
Counts (descriptive only): in the DEV HTS (the training data of the adopted models: all compounds, positives, hit rate), in the LOCKED split (labels listed only; not scored), in the ChEMBL benchmark rows (kv7_benchmark_compounds.csv; not used for training the adopted models), and in the reference compounds. Up to 3 dev positives per chemotype are printed.
Usage: python scripts/chemotype_census.py
"""
from __future__ import annotations

import pandas as pd
from rdkit import Chem, RDLogger

from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
CHEMOTYPES = {
    "retigabine_carbamate (N-linker, any acyl)": (["[NX3;H1](C(=O)[#6,#8])c1ccc([NX3][CH2]c)cc1"], "CCOC(=O)Nc1ccc(NCc2ccc(F)cc2)cc1N"),
    "retigabine_carbamate with ortho-NH2": (["[NX3;H1](C(=O)O[CX4])c1ccc([NX3][CH2]c)cc1[NH2]", "[NX3;H1](C(=O)O[CX4])c1ccc([NX3][CH2]c)nc1[NH2]"], "CCOC(=O)Nc1ccc(NCc2ccc(F)cc2)nc1N"),
    "ICA benzamide (N-halo/alkyl-pyridinyl or pyrimidinyl)": (["[NH](C(=O)c)c1ccc([Cl,Br,F,$([CX4])])nc1", "[NH](C(=O)c)c1cnc([Cl,Br,F,$([CX4])])nc1"], "O=C(Nc1cnc(Cl)nc1)c1ccc(F)c(F)c1"),
    "ML213-type, broad (N-aryl cycloalkyl carboxamide)": (["c[NH]C(=O)[CX4;R]"], "Cc1cc(C)c(NC(=O)C2CC3CCC2C3)c(C)c1"),
    "ML213-type, strict (N-aryl norbornane carboxamide)": (["c[NH]C(=O)C1CC2CCC1C2"], "Cc1cc(C)c(NC(=O)C2CC3CCC2C3)c(C)c1"),
    "acrylamide (N-(1-arylethyl) cinnamamide)": (["c[CH]([CH3])[NH]C(=O)[CH]=[CH]c"], "C[C@H](NC(=O)/C=C/c1ccccc1)c1cccc(N2CCOCC2)c1"),
    "cinnamamide, broad (N-alkyl)": (["[CX4][NH]C(=O)[CH]=[CH]c"], "C[C@H](NC(=O)/C=C/c1ccccc1)c1cccc(N2CCOCC2)c1"),
    "3-aryl-3-substituted oxindole (BMS-204352 type)": (["O=C1Nc2ccccc2C1([#6,F,O,N])c"], "COc1ccc(Cl)cc1C1(F)C(=O)Nc2cc(C(F)(F)F)ccc21"),
    "fenamate / diclofenac-type diarylamine acid": (["[OH]C(=O)c1ccccc1[NH]c", "[OH]C(=O)[CH2]c1ccccc1[NH]c"], "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl"),
    "QO-58-type pyrazolo[1,5-a]pyrimidin-7(4H)-one": (["O=c1cc[nH]c2ccnn12"], "O=c1cc(-c2cc(F)c(Cl)nc2Cl)[nH]c2c(-c3ccccc3)c(C(F)(F)F)nn12"),
    "2-sulfonylpyrimidine (screen series)": (["[#6]S(=O)(=O)c1ncccn1"], "CS(=O)(=O)c1ncccn1"),
}


def main():
    ensure_directories()
    P_ = DIRS["processed"]
    pats = {}
    for k, (sm, ref) in CHEMOTYPES.items():
        ps = [Chem.MolFromSmarts(s) for s in sm]
        if any(p is None for p in ps):
            print(f"WARNING: SMARTS for {k} does not parse")
            continue
        pats[k] = ps
        rm = Chem.MolFromSmiles(ref)
        ok = rm is not None and any(rm.HasSubstructMatch(p) for p in ps)
        if not ok:
            print(f"WARNING: SMARTS of '{k}' does NOT match its own reference SMILES ({ref}); read the counts for it with that in mind")
    sp = pd.read_csv(P_ / "hts_split.csv")
    smi_col = "smiles_std" if "smiles_std" in sp.columns else "smiles"
    sp["mol"] = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in sp[smi_col]]
    sp = sp[sp["mol"].notna()].reset_index(drop=True)
    dev, lock = sp[sp["split"] == "dev"], sp[sp["split"] == "locked"]
    print(f"dev HTS: {len(dev)} compounds, {int(dev['label'].sum())} positives (rate {100 * dev['label'].mean():.2f} %); locked: {len(lock)} compounds, {int(lock['label'].sum())} positives (labels listed, nothing scored)")
    bm = pd.read_csv(P_ / "kv7_benchmark_compounds.csv")
    bcol = [c for c in bm.columns if "smiles" in c.lower()][0]
    bmols = [Chem.MolFromSmiles(s) for s in bm[bcol].astype(str)]
    print(f"ChEMBL benchmark rows: {len(bm)} (columns {list(bm.columns)[:12]})")
    rows = []
    print(f"\n{'chemotype':58s} {'dev all':>8s} {'dev pos':>8s} {'rate %':>7s} {'locked pos':>10s} {'ChEMBL':>7s}")
    ex = {}
    for k, ps in pats.items():
        hit = lambda m: m is not None and any(m.HasSubstructMatch(p) for p in ps)
        d = dev["mol"].map(hit)
        l = lock["mol"].map(hit)
        b = sum(hit(m) for m in bmols)
        nd, npos = int(d.sum()), int((d & (dev["label"] == 1)).sum())
        nl = int((l & (lock["label"] == 1)).sum())
        rate = 100 * npos / nd if nd else float("nan")
        print(f"{k:58s} {nd:8d} {npos:8d} {rate:7.1f} {nl:10d} {b:7d}")
        ex[k] = list(dev.loc[d & (dev["label"] == 1), smi_col].head(3))
        rows.append({"chemotype": k, "dev_all": nd, "dev_pos": npos, "dev_rate_pct": rate, "locked_pos": nl, "chembl_rows": b})
    print("\nexamples (up to 3 dev positives per chemotype):")
    for k, v in ex.items():
        if v:
            print(f"   {k}: {v}")
    pd.DataFrame(rows).to_csv(DIRS["reports"] / "e111a_chemotype_census.csv", index=False)
    print("\nDescriptive only: no gate. A SMARTS match is a 2D substructure, not proof of the same binding mode; the reference SMILES were written from memory.")


if __name__ == "__main__":
    main()
