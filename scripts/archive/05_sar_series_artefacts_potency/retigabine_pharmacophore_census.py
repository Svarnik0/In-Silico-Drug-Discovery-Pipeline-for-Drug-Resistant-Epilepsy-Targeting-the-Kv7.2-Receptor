#!/usr/bin/env python
"""
E85a: census of retigabine-site pharmacophore classes in the full PubChem KCNQ2 screen (AID 2239 / 2287 / 2282), no wet lab, nothing trained on PubChem.
Declared in docs/experiment_log.md BEFORE it is run. Class = acylamino-aryl (carbamate or amide NH on a benzene ring) with a para substituent that links to a terminal aromatic ring through ONE atom (N, O, S) or a CH2-CH2/CH2 carbon bridge, plus the inverted ArCH2-N(H)-Ar topology and a generic para-substituted acylanilide as the background class.
Usage: python scripts/retigabine_pharmacophore_census.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from common import DIRS, ensure_directories
from pubchem_kcnq2_fetch import outcome, per_cid, table
from train_hts_models import compute_features
from transfer_chembl_test import dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
AC = "[#6,#8]C(=O)[NX3;H1]c1ccc({P})cc1"
CLASSES = {  # first match wins, in this order
    "N_linker": AC.format(P="[NX3;!$(N-C=O);!$(N-S(=O)=O)][CH2]c"),
    "O_linker": AC.format(P="[OX2][CH2]c"),
    "S_linker": AC.format(P="[SX2][CH2]c"),
    "C_linker": AC.format(P="[$([CH2][CH2]c),$([CH2](c)c)]"),
    "inverted_N": AC.format(P="[CH2][NX3;H1]c"),
    "other_para_acylanilide": AC.format(P="[!#1]"),
}
PAT = {k: Chem.MolFromSmarts(v) for k, v in CLASSES.items()}
ORTHO_NH2 = Chem.MolFromSmarts("[#6,#8]C(=O)[NX3;H1]c1c([NH2])cc([NX3][CH2]c)cc1")


def klass(m):
    for k, p in PAT.items():
        if m.HasSubstructMatch(p):
            return k
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    raw = table(2239, ext)
    raw["out"] = outcome(raw)
    raw["PUBCHEM_CID"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["PUBCHEM_CID"]).drop_duplicates("PUBCHEM_CID")
    raw["cid"] = raw["PUBCHEM_CID"].astype(int)
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    rows = []
    for cid, s, o in zip(raw["cid"], raw[smi_col], raw["out"]):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        k = klass(m)
        if k:
            rows.append(dict(cid=cid, smiles=s, cls=k, orthoNH2=m.HasSubstructMatch(ORTHO_NH2), active=o == "active"))
    d = pd.DataFrame(rows)
    print(f"{len(raw)} compounds scanned; {len(d)} in a pharmacophore class")
    o87, o82 = per_cid(table(2287, ext)), per_cid(table(2282, ext))
    d["t87"] = d["cid"].isin(o87.index)
    d["a87"] = d["cid"].map(lambda c: o87.get(c) == "active")
    d["a82"] = d["cid"].map(lambda c: o82.get(c) == "active")
    sp = pd.read_csv(P_ / "hts_split.csv")
    devset = set(sp.loc[sp["split"] == "dev", "smiles_std"].dropna())
    d["std"] = [Chem.MolToSmiles(standardize(s)) if standardize(s) is not None else None for s in d["smiles"]]
    d["in_dev"] = d["std"].isin(devset)

    print("\n== Census: class, n, primary active (AID 2239), confirmed in 2287 of tested, parental-active 2282, in dev, ortho-amino (retigabine-like) ==")
    for k in CLASSES:
        g = d[d["cls"] == k]
        print(f"  {k:24s} n {len(g):5d}  active {int(g['active'].sum()):4d} ({100 * g['active'].mean() if len(g) else 0:5.1f} %)  2287 {int(g['a87'].sum())}/{int(g['t87'].sum())}  2282 {int(g['a82'].sum())}  dev {int(g['in_dev'].sum())}  ortho-NH2 {int(g['orthoNH2'].sum())}")

    # model scores for the linker classes (dev-trained models; dev members flagged)
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    ydev = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    bag = fit_bag(X, ydev, par, n=3 if a.quick else 8)
    ok = d["std"].notna().to_numpy()
    cc, dd = compute_features(list(d.loc[ok, "std"]), a.workers)
    d["BAG8"] = np.nan
    d.loc[ok, "BAG8"] = bag_logit(bag, matrix(cc, dd, keep))
    print("\nBAG8 score by class (median; share of class above the median score of all dev positives is not computed here)")
    for k in CLASSES:
        g = d[d["cls"] == k]
        if len(g):
            print(f"  {k:24s} median BAG8 {g['BAG8'].median():+.2f}  actives' median {g.loc[g['active'], 'BAG8'].median() if g['active'].any() else float('nan'):+.2f}")
    for k in ("N_linker", "O_linker", "S_linker", "C_linker", "inverted_N"):
        g = d[d["cls"] == k]
        if 0 < len(g) <= 80:
            print(f"\n-- {k} ({len(g)} compounds): active / 2287 / 2282 / dev / BAG8 / SMILES")
            for _, r in g.sort_values("active", ascending=False).iterrows():
                print(f"   {int(r['active'])} {int(r['a87'])} {int(r['a82'])} {int(r['in_dev'])} {r['BAG8']:+.2f}  {r['smiles']}")
    # readings
    link = d[d["cls"].isin(["N_linker", "O_linker", "S_linker", "C_linker"])]
    n_ = d[d["cls"] == "N_linker"]
    oth = d[d["cls"].isin(["O_linker", "S_linker", "C_linker"])]
    p1 = len(link) >= 20
    rn, ro = (n_["active"].mean() if len(n_) else np.nan), (oth["active"].mean() if len(oth) else np.nan)
    p2 = len(n_) >= 5 and len(oth) >= 10 and rn >= 3 * max(ro, 1e-9)
    print(f"\n== PRE-DECLARED READINGS (E85a), descriptive; nothing adopted ==")
    print(f"  P1 enough compounds to read (>= 20 in the N/O/S/C linker classes): {p1} (n = {len(link)})")
    print(f"  P2 N-linker enrichment (primary-active rate N >= 3 x pooled O/S/C, with >= 5 N and >= 10 O/S/C): {p2 if p1 else 'too few'}  (N {rn:.3f} of {len(n_)}; O/S/C {ro:.3f} of {len(oth)})")
    d.to_csv(R / "e85a_pharmacophore_census.csv", index=False)


if __name__ == "__main__":
    main()
