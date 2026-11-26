#!/usr/bin/env python
"""
Step 1 of the quality plan (E32): INVENTORY what we have for a gold test set. Counts only; nothing is trained or scored, no locked row is read for any
evaluation purpose (dev rows only; the locked rows are used to train the final model, so they cannot judge a new version).

Candidate gold sets (definitions frozen now):
  G-A  patch-clamp set     dev HTS compounds with an AID 2603 patch-clamp result: active = 1, inactive = 0.
  G-B  failed-confirmation primary-screen hits that the confirmatory flux assay (AID 2287) did NOT reproduce (data/processed/hts_excluded.csv): label 0.
                           Not a test set by itself (they were never positives), a source of non-reproducible 'hits' for step 2/3.
  G-C  novel literature    ChEMBL potent openers (class opener_potent) with max Tanimoto < 0.40 to every HTS positive AND a Murcko scaffold absent from
                           the HTS compounds; negatives would be the property-matched decoys (kv7_decoys.csv). Caveat: ChEMBL positives vs ZINC decoys
                           differ by SOURCE, which inflates any AUC; a result on G-C is only meaningful as a comparison between two models.
Usability rule (frozen): a set can support an AUC comparison only with >= 30 positives, >= 30 negatives and >= 15 distinct clusters among the positives.
Smaller sets are descriptive only. The script also prints the approximate 95 % half-width of an AUC (Hanley-McNeil) for the set size.

Usage: python scripts/gold_set_inventory.py        Output: reports/gold_set_inventory.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
MIN_POS, MIN_NEG, MIN_CLUSTERS, NOVEL_SIM = 30, 30, 15, 0.40


def half_width(auc, n1, n2):
    if n1 < 2 or n2 < 2:
        return float("nan")
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n2 - 1) * (q2 - auc ** 2)) / (n1 * n2))
    return float(1.96 * se)


def verdict(name, n_pos, n_neg, n_clusters, out):
    ok = n_pos >= MIN_POS and n_neg >= MIN_NEG and n_clusters >= MIN_CLUSTERS
    h = {a: round(half_width(a, n_pos, n_neg), 3) for a in (0.60, 0.70, 0.80)}
    print(f"  -> {name}: {n_pos} positives, {n_neg} negatives, {n_clusters} positive clusters: "
          f"{'USABLE for an AUC comparison' if ok else 'DESCRIPTIVE ONLY'}; 95% half-width of an AUC at 0.60/0.70/0.80 is about {h[0.60]}/{h[0.70]}/{h[0.80]}")
    out[name] = {"n_pos": int(n_pos), "n_neg": int(n_neg), "n_pos_clusters": int(n_clusters), "usable": bool(ok), "auc_half_width": h}


def scaffold(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:  # noqa: BLE001
        return None


def main():
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    out = {}
    sp = pd.read_csv(P / "hts_split.csv")
    for c in ("conf_2603", "conf_2558"):
        sp[c] = sp[c].astype(str).str.lower() if c in sp else "untested"
    dev = sp[sp["split"] == "dev"]
    print(f"HTS: {len(sp)} compounds ({int(sp['label'].sum())} positives); dev {len(dev)} ({int(dev['label'].sum())} positives)")

    print("\n== Evidence ladder among dev POSITIVES (flux-confirmed hits) ==")
    pos = dev[dev["label"] == 1]
    print(pd.crosstab(pos["conf_2558"], pos["conf_2603"]).to_string())
    print("\nAmong dev NEGATIVES with a patch-clamp result:", dev[dev["label"] == 0]["conf_2603"].value_counts().to_dict())

    print("\n== G-A patch-clamp set (dev only) ==")
    ga = dev[dev["conf_2603"].isin(["active", "inactive"])]
    ga_pos, ga_neg = ga[ga["conf_2603"] == "active"], ga[ga["conf_2603"] == "inactive"]
    print(f"  patch-clamp active {len(ga_pos)} (of which flux-confirmed positives {int((ga_pos['label'] == 1).sum())}), inactive {len(ga_neg)} "
          f"(flux-confirmed positives that FAILED patch clamp {int((ga_neg['label'] == 1).sum())})")
    verdict("G-A", len(ga_pos), len(ga_neg), ga_pos["cluster"].nunique() if "cluster" in ga_pos else 0, out)

    print("\n== G-B failed confirmation (primary hit, not reproduced) ==")
    ex = P / "hts_excluded.csv"
    if ex.exists():
        e = pd.read_csv(ex)
        print("  excluded reasons:", e["excluded"].value_counts().to_dict())
        out["G-B_failed_confirmation"] = int((e["excluded"] == "failed_confirmation").sum())
        print(f"  usable as extra 'non-reproducible hit' examples: {out['G-B_failed_confirmation']}")
    else:
        print("  hts_excluded.csv not found")

    print("\n== G-C novel literature actives (ChEMBL potent openers not like the HTS) ==")
    bm = P / "kv7_benchmark_compounds.csv"
    if bm.exists():
        b = pd.read_csv(bm)
        print("  benchmark classes:", b["class"].value_counts().to_dict())
        pot = b[b["class"] == "opener_potent"].reset_index(drop=True)
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        pos_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if Chem.MolFromSmiles(s) is not None]
        hts_scaf = {scaffold(s) for s in sp["smiles_std"]}
        rows = []
        for s in pot["smiles"]:
            m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            if m is None:
                rows.append((np.nan, None))
                continue
            rows.append((max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), pos_fps)), scaffold(s)))
        pot["max_sim_hts_pos"] = [r[0] for r in rows]
        pot["scaf_in_hts"] = [r[1] in hts_scaf for r in rows]
        novel = pot[(pot["max_sim_hts_pos"] < NOVEL_SIM) & (~pot["scaf_in_hts"])]
        print(f"  potent openers {len(pot)}; max Tanimoto to HTS positives < {NOVEL_SIM}: {int((pot['max_sim_hts_pos'] < NOVEL_SIM).sum())}; "
              f"scaffold absent from HTS: {int((~pot['scaf_in_hts']).sum())}; BOTH (novel): {len(novel)}")
        dec = P / "kv7_decoys.csv"
        n_dec = len(pd.read_csv(dec)) if dec.exists() else 0
        print(f"  property-matched decoys available: {n_dec} (they come from ZINC, the positives from ChEMBL: source bias, see docstring)")
        # the benchmark file has no cluster column: cluster by Murcko generic scaffold (a conservative proxy for chemotype)
        ncl = novel["smiles"].map(scaffold).nunique() if len(novel) else 0
        verdict("G-C", len(novel), n_dec, ncl, out)
    else:
        print("  kv7_benchmark_compounds.csv not found")
    (R / "gold_set_inventory.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved reports/gold_set_inventory.json. Decision rule: if no set is USABLE, step 3 can only be descriptive, and we say so in the log.")


if __name__ == "__main__":
    main()