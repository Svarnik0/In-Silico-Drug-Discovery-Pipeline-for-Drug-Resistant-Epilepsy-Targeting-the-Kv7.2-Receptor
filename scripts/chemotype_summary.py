#!/usr/bin/env python
"""
E37: collapse the best-supported HTS actives (reports/evidence_ranked_actives.csv, tiers 1-2, no counted flag) into chemotypes, and add shown-not-counted
'nuisance alerts' (reactive, redox / chelating, fluorescent or interference-prone substructures) for an expert to review. Rules are declared in the log (E37).
Output: reports/chemotype_summary.csv (one row per chemotype) and reports/chemotype_members.csv (every compound with its chemotype and alerts).
Usage: python scripts/chemotype_summary.py [--sim 0.50] [--all-tiers]     (the default IS the declared value)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
ALERTS = {
    "sulfonyl_azine_SNAr": "[c;$(c(:n):n),$(c(:n):s),$(c(:n):o)]S(=O)(=O)[#6]",
    "schiff_base": "[CX3;H1]([#6])=[NX2;!$(N[N,O])][#6]",
    "acyl_hydrazone": "[CX3]=[NX2][NX3][CX3]=O",
    "nitro_aromatic": "c[N+](=O)[O-]",
    "diphenol": "c([OH])c[OH]",
    "phenol_chelator": "[OH]c:c[$([CX3]=[NX2]),$([N+](=O)[O-]),$(c:n),$(C=O)]",
    "michael_acceptor": "[C;!a]=[C;!a][C;!a]=O",
    "thioester": "[SX2][CX3]=O",
    "alkyl_halide": "[CX4][Cl,Br,I]",
    "dicarbonyl_13": "[CX3](=O)[CX4][CX3]=O",
    "phenazine_acridine": "[$(c1ccc2nc3ccccc3nc2c1),$(c1ccc2nc3ccccc3cc2c1)]",
    "coumarin": "O=c1ccc2ccccc2o1",
}
PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in ALERTS.items()}


def fused_aromatic_rings(mol):
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    best, seen = 0, set()
    for i in range(len(rings)):
        if i in seen:
            continue
        comp, stack = {i}, [i]
        while stack:
            a = stack.pop()
            for j in range(len(rings)):
                if j not in comp and len(rings[a] & rings[j]) >= 2:
                    comp.add(j)
                    stack.append(j)
        seen |= comp
        best = max(best, len(comp))
    return best


def alerts(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    out = [k for k, p in PATTERNS.items() if m.HasSubstructMatch(p)]
    if fused_aromatic_rings(m) >= 3 and "phenazine_acridine" not in out:
        out.append("fused_aromatic_3plus")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", type=float, default=0.50)
    ap.add_argument("--all-tiers", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    t = pd.read_csv(R / "evidence_ranked_actives.csv")
    t = t if a.all_tiers else t[(t["tier"] <= 2) & (t["n_flags"] == 0)]
    t = t.reset_index(drop=True)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in t["smiles"]]
    dists = []
    for i in range(1, len(fps)):
        dists.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    clusters = Butina.ClusterData(dists, len(fps), 1 - a.sim, isDistData=True)
    cid_of = np.zeros(len(t), int)
    for k, members in enumerate(clusters, 1):
        for i in members:
            cid_of[i] = k
    t["chemotype"] = cid_of
    t["alerts"] = [alerts(s) for s in t["smiles"]]
    t["n_alerts"] = t["alerts"].map(len)
    t["alert_text"] = t["alerts"].map(", ".join)
    t["w236_rank"] = t["w236"].map({"inactive": 0, "untested": 1, "active": 2}).fillna(1)
    rows = []
    for k, g in t.groupby("chemotype"):
        rep = g.sort_values(["tier", "n_flags", "n_alerts", "thiocarbonyl", "w236_rank", "order"]).iloc[0]
        rows.append({"chemotype": k, "size": len(g), "rep_cid": rep["cid"], "rep_smiles": rep["smiles"], "tier": int(g["tier"].min()), "rep_tier": int(rep["tier"]),
                     "patch_clamp_active": int((g["pc"] == "active").sum()), "w236_inactive": int((g["w236"] == "inactive").sum()),
                     "pc_active_and_w236_inactive": int(((g["pc"] == "active") & (g["w236"] == "inactive")).sum()),
                     "rep_alerts": rep["alert_text"], "alert_share": round(float((g["n_alerts"] > 0).mean()), 2), "thiocarbonyl": int(g["thiocarbonyl"].sum()),
                     "best_order": int(g["order"].min())})
    s = pd.DataFrame(rows).sort_values(["rep_tier", "alert_share", "size", "best_order"], ascending=[True, True, False, True]).reset_index(drop=True)
    s.insert(0, "rank", range(1, len(s) + 1))
    s.to_csv(R / "chemotype_summary.csv", index=False)
    t.drop(columns=["alerts", "w236_rank"]).to_csv(R / "chemotype_members.csv", index=False)

    pd.set_option("display.width", 250)
    print(f"{len(t)} compounds -> {len(s)} chemotypes (Tanimoto >= {a.sim}); sizes: " + str(s["size"].value_counts().sort_index().to_dict()))
    print(f"compounds with at least one nuisance alert: {int((t['n_alerts'] > 0).sum())} of {len(t)}; alert counts: " +
          str(pd.Series([x for al in t["alerts"] for x in al]).value_counts().to_dict()))
    print(f"\nChemotypes containing a patch-clamp-active AND W236L-inactive compound ({int((s['pc_active_and_w236_inactive'] > 0).sum())}):")
    print(s[s["pc_active_and_w236_inactive"] > 0][["rank", "size", "rep_cid", "rep_smiles", "rep_alerts"]].to_string(index=False, max_colwidth=70))
    print("\nTop 25 chemotypes (tier of representative, fewer alerts, larger cluster):")
    print(s[["rank", "size", "rep_tier", "rep_cid", "rep_smiles", "patch_clamp_active", "w236_inactive", "rep_alerts", "thiocarbonyl"]].head(25).to_string(index=False, max_colwidth=62))
    print("\nSaved reports/chemotype_summary.csv and reports/chemotype_members.csv. Alerts are prompts for expert review, not verdicts.")


if __name__ == "__main__":
    main()
