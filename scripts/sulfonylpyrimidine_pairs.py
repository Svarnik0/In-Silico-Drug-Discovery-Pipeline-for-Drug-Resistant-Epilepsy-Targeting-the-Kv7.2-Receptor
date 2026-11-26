#!/usr/bin/env python
"""
E80: sulfonylpyrimidine matched pairs from existing PubChem data (no wet lab). Declared in docs/experiment_log.md BEFORE it is run.
Reads data/external/pubchem/AID_2239.csv (+ 2287, 2282), reports/hts_split.csv; trains nothing on PubChem (BAG8/C2 are fitted on the dev HTS only).
Usage: python scripts/sulfonylpyrimidine_pairs.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from common import DIRS, ensure_directories
from pubchem_kcnq2_fetch import outcome, per_cid, table
from train_hts_models import compute_features
from transfer_chembl_test import fit, matrix, dev_features

RDLogger.DisableLog("rdApp.*")
CORE = "O=C([NX3])c1nc({X})ncc1"
PAT = {
    "sulfone": CORE.format(X="[SX4](=O)(=O)[#6]"),
    "sulfoxide": CORE.format(X="[SX3](=O)[#6]"),
    "thioether": CORE.format(X="[SX2][#6]"),
    "halogen": CORE.format(X="[Cl,Br,F,I]"),
    "any": CORE.format(X="[!#1]"),
}
PAT = {k: Chem.MolFromSmarts(v) for k, v in PAT.items()}
CL5 = Chem.MolFromSmarts("O=C([NX3])c1nc([!#1])ncc1Cl")
TDA = Chem.MolFromSmarts("C(=O)[NH]c1nncs1")
OX = AllChem.ReactionFromSmarts("[#6:1][SX4:2](=O)(=O)[c:3]>>[#6:1][S:2][c:3]")
OX2 = AllChem.ReactionFromSmarts("[#6:1][SX4:2](=O)(=O)[c:3]>>[#6:1][S:2](=O)[c:3]")


def klass(m):
    for k in ("sulfone", "sulfoxide", "thioether", "halogen"):
        if m.HasSubstructMatch(PAT[k]):
            return k
    return "other" if m.HasSubstructMatch(PAT["any"]) else None


def reduced(m, rxn):
    out = set()
    for ps in rxn.RunReactants((m,)):
        try:
            Chem.SanitizeMol(ps[0])
            out.add(Chem.MolToSmiles(ps[0]))
        except Exception:
            pass
    return out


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
    cands = [c for c in raw.columns if "SMILES" in c.upper()]
    if not cands:
        raise SystemExit(f"no SMILES column in AID 2239 table: {list(raw.columns)}")
    smi_col = cands[0]
    print("SMILES column:", smi_col)
    print(f"AID 2239: {len(raw)} compounds; scanning for the pyrimidine-4-carboxamide core ...")
    rows = []
    for cid, s, o in zip(raw["cid"], raw[smi_col], raw["out"]):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None or not m.HasSubstructMatch(PAT["any"]):
            continue
        k = klass(m)
        rows.append(dict(cid=cid, smiles=s, mol=m, x=k, c5cl=m.HasSubstructMatch(CL5), tda=m.HasSubstructMatch(TDA), active=o == "active"))
    d = pd.DataFrame(rows)
    print(f"{len(d)} compounds with the 2-X-pyrimidine-4-carboxamide core")
    o87, o82 = per_cid(table(2287, ext)), per_cid(table(2282, ext))
    d["t87"] = d["cid"].isin(o87.index)
    d["a87"] = d["cid"].map(lambda c: o87.get(c) == "active")
    d["a82"] = d["cid"].map(lambda c: o82.get(c) == "active")
    sp = pd.read_csv(P_ / "hts_split.csv")
    devset = set(sp.loc[sp["split"] == "dev", "smiles_std"].dropna())
    d["std"] = [Chem.MolToSmiles(standardize(s)) if standardize(s) is not None else None for s in d["smiles"]]
    d["in_dev"] = d["std"].isin(devset)

    print("\n== Table: X group x 5-chloro x amide partner (n, primary active, confirmed in 2287 of tested, active in parental 2282, in dev)")
    for (x, c5, tda), g in d.groupby(["x", "c5cl", "tda"]):
        print(f"  X={x:9s} 5-Cl={int(c5)} thiadiazole-amide={int(tda)}  n {len(g):4d}  active {int(g['active'].sum()):3d} ({100 * g['active'].mean():5.1f} %)  2287 active {int(g['a87'].sum())}/{int(g['t87'].sum())}  2282 active {int(g['a82'].sum())}  in dev {int(g['in_dev'].sum())}")

    ser = d[(d["x"] == "sulfone") & d["tda"]]
    print(f"\nsulfone + thiadiazole amide (the series): {len(ser)} compounds, {int(ser['active'].sum())} active, {int(ser['a82'].sum())} of the actives active in parental cells")
    print("\nActives that are NOT sulfone + thiadiazole amide:")
    for _, r in d[d["active"] & ~((d["x"] == "sulfone") & d["tda"])].iterrows():
        print(f"   {r['x']:9s} tda={int(r['tda'])} {r['smiles']}")
    print("\nInactive sulfone + thiadiazole amide members:")
    for _, r in ser[~ser["active"]].iterrows():
        print(f"   {r['smiles']}")

    # exact matched pairs sulfone -> thioether / sulfoxide
    byst = {}
    for i, r in d.iterrows():
        byst.setdefault(Chem.MolToSmiles(r["mol"]), []).append(i)
    pairs = []
    for i, r in d[d["x"] == "sulfone"].iterrows():
        for tag, rxn in (("thioether", OX), ("sulfoxide", OX2)):
            for t in reduced(r["mol"], rxn):
                for j in byst.get(t, []):
                    pairs.append((i, j, tag))
    print(f"\nExact matched pairs found: {len(pairs)} ({sum(p[2] == 'thioether' for p in pairs)} sulfone/thioether, {sum(p[2] == 'sulfoxide' for p in pairs)} sulfone/sulfoxide)")

    # model scores for all core compounds (models fitted on the dev HTS only)
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    ydev = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    c2 = fit(X, ydev, par)
    bag = fit_bag(X, ydev, par, n=3 if a.quick else 8)
    sm = [s for s in d["std"]]
    ok = np.array([s is not None for s in sm])
    cc, dd = compute_features([s for s in sm if s], a.workers)
    Xp = matrix(cc, dd, keep)
    d["BAG8"], d["C2"] = np.nan, np.nan
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    d.loc[ok, "BAG8"] = bag_logit(bag, Xp)
    d.loc[ok, "C2"] = lg(c2.predict_proba(Xp)[:, 1])
    print("\nPair table (sulfone first): outcomes, dev membership, BAG8 and C2 scores")
    usable = 0
    right = 0
    for i, j, tag in pairs:
        a_, b_ = d.loc[i], d.loc[j]
        nd = not a_["in_dev"] and not b_["in_dev"]
        print(f"  {tag:9s} sulfone {'ACTIVE' if a_['active'] else 'inactive'} / twin {'ACTIVE' if b_['active'] else 'inactive'}  dev {int(a_['in_dev'])}/{int(b_['in_dev'])}  BAG8 {a_['BAG8']:.2f} vs {b_['BAG8']:.2f}  C2 {a_['C2']:.2f} vs {b_['C2']:.2f}  {a_['smiles']}")
        if tag == "thioether" and nd:
            usable += 1
            right += int(a_["BAG8"] > b_["BAG8"])
    # readings
    thio = d[(d["x"] == "thioether") & d["tda"]]
    oth = d[(d["x"] == "sulfone") & ~d["tda"]]
    rs, rt = ser["active"].mean() if len(ser) else np.nan, thio["active"].mean() if len(thio) else np.nan
    ro = oth["active"].mean() if len(oth) else np.nan
    r1 = len(thio) >= 5 and rs >= 10 * max(rt, 1e-9) if len(thio) else False
    r2 = len(oth) >= 10 and rs >= 10 * max(ro, 1e-9)
    act = ser[ser["active"]]
    r3 = len(act) > 0 and act["a82"].mean() <= 0.10
    r4 = usable >= 5 and right / usable >= 0.75
    print(f"\n== PRE-DECLARED READINGS (E80), descriptive ==")
    print(f"  R1 warhead-dependent: thioether twins with thiadiazole amide n={len(thio)}, active rate {rt:.3f}; series rate {rs:.3f} -> {r1}")
    print(f"  R2 partner-dependent: sulfone + other partner n={len(oth)}, active rate {ro:.3f} -> {r2}")
    print(f"  R3 not a parental-cell artefact: {int(act['a82'].sum()) if len(act) else 0} of {len(act)} series actives active in AID 2282 -> {r3}")
    print(f"  R4 model orders pairs: usable pairs (sulfone/thioether, neither in dev) {usable}, BAG8 sulfone higher in {right} -> {r4 if usable >= 5 else 'too few pairs'}")
    print("No mechanism can be concluded without a lab test; nothing adopted.")
    d.drop(columns=["mol"]).to_csv(R / "e80_sulfonylpyrimidine_table.csv", index=False)


if __name__ == "__main__":
    main()
