"""
Gate 2.7: build property-matched decoys for the potent actives.

Pool: ZINC250k (a public set of drug-like, purchasable-style molecules, downloaded from GitHub on first use).
Pool molecules are standardized exactly like the ChEMBL compounds (largest fragment, neutralized), because the raw
ZINC SMILES contain protonated amines that would otherwise differ systematically from the neutral actives.

For every potent active it picks --per-active decoys that
  - are the NEAREST pool molecules in property space (MW, logP, TPSA, HBD, HBA, rotatable bonds, formal charge):
    matching starts tight (integer properties exact) and widens only if too few candidates exist,
  - have max Tanimoto (Morgan r2, 2048 bits) < --max-sim to EVERY known opener in the benchmark (potent, weak,
    inactive, qualitative), so that a decoy is very unlikely to be a hidden opener,
  - are used only once.
Decoys inherit the cluster-based fold of their active.

Outputs: data/processed/kv7_decoys.csv, reports/decoy_quality.json (+ printed PASS/WARN per property)
Compute note: docking cost scales with the decoy count, so the default is 10 per active (about 2,400 decoys).

Usage: python scripts/chembl_track/make_decoys.py [--per-active 10] [--pool-size 100000] [--max-sim 0.35]
       python scripts/chembl_track/make_decoys.py --max-sim 1.01 --tag _uncapped   # no similarity cap: measures the cap's bias
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from scipy import stats

from build_benchmark import standardize
from common import DIRS, ensure_directories, make_session

RDLogger.DisableLog("rdApp.*")
POOL_URL = "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"
PROPS = ["mol_weight", "logp", "tpsa", "hbd", "hba", "rot_bonds"]
WINDOWS = {"mol_weight": 30.0, "logp": 0.6, "tpsa": 15.0, "hbd": 1, "hba": 1, "rot_bonds": 2}  # also the distance weights
KS_LIMIT, SMD_LIMIT = 0.20, 0.20  # quality limits chosen before seeing results


def properties(mol):
    return {"mol_weight": Descriptors.MolWt(mol), "logp": Crippen.MolLogP(mol), "tpsa": rdMolDescriptors.CalcTPSA(mol),
            "hbd": rdMolDescriptors.CalcNumHBD(mol), "hba": rdMolDescriptors.CalcNumHBA(mol),
            "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol), "formal_charge": Chem.GetFormalCharge(mol)}


def load_pool(pool_size, seed):
    raw_dir = DIRS["raw_decoy_pool"] if "raw_decoy_pool" in DIRS else DIRS["geo_raw"].parent / "decoy_pool"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / "zinc250k.csv"
    if not raw.exists():
        print("Downloading the ZINC250k pool ...")
        response = make_session("KCNQ2-decoys/1.0").get(POOL_URL, timeout=300)
        response.raise_for_status()
        raw.write_bytes(response.content)
    cache = DIRS["processed"] / f"decoy_pool_props_{pool_size}_{seed}.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    pool = pd.read_csv(raw)
    pool["smiles"] = pool["smiles"].str.strip()
    pool = pool.sample(n=min(pool_size, len(pool)), random_state=seed).reset_index(drop=True)
    rows = []
    for number, smiles in enumerate(pool["smiles"]):
        mol = standardize(smiles)
        if mol is None:
            continue
        rows.append({"smiles": Chem.MolToSmiles(mol), **properties(mol)})
        if number % 20000 == 0 and number:
            print(f"  standardized {number} pool molecules")
    table = pd.DataFrame(rows).drop_duplicates("smiles").reset_index(drop=True)
    table.to_csv(cache, index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-active", type=int, default=10)
    parser.add_argument("--pool-size", type=int, default=100000)
    parser.add_argument("--max-sim", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="", help="suffix for output files, e.g. _uncapped")
    args = parser.parse_args()

    ensure_directories()
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    actives = bench[bench["class"] == "opener_potent"].reset_index(drop=True)
    openers = bench[bench["class"].isin(["opener_potent", "opener_weak", "opener_inactive", "opener_qualitative"])]
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in openers["smiles"]]
    known = set(bench["smiles"])

    pool = load_pool(args.pool_size, args.seed)
    pool = pool[~pool["smiles"].isin(known)].reset_index(drop=True)
    print(f"Pool: {len(pool)} molecules after standardization; actives to match: {len(actives)}")
    values = {p: pool[p].to_numpy() for p in PROPS + ["formal_charge"]}
    rng = np.random.default_rng(args.seed)
    used, fp_cache, rows, shortfalls = set(), {}, [], []

    scale = np.array([WINDOWS[p] for p in PROPS], dtype=float)
    matrix = np.column_stack([values[p] for p in PROPS])
    for _, active in actives.sample(frac=1.0, random_state=args.seed).iterrows():
        target = np.array([active[p] for p in PROPS], dtype=float)
        chosen, seen = [], set()
        for widen in (0.35, 0.7, 1.0, 1.5, 2.0):  # integer properties are matched exactly in the first two passes
            if len(chosen) == args.per_active:
                break
            within = np.all(np.abs(matrix - target) <= scale * widen, axis=1) & (values["formal_charge"] == active["formal_charge"])
            idx = np.where(within)[0]
            idx = np.array([i for i in idx if i not in used and i not in seen], dtype=int)
            if len(idx) == 0:
                continue
            distance = (((matrix[idx] - target) / scale) ** 2).sum(axis=1)
            nearest = idx[np.argsort(distance, kind="stable")[: args.per_active * 8]]
            passing = []
            for i in nearest:
                seen.add(int(i))
                if i not in fp_cache:
                    fp_cache[i] = fpgen.GetFingerprint(Chem.MolFromSmiles(pool.at[i, "smiles"]))
                max_sim = max(DataStructs.BulkTanimotoSimilarity(fp_cache[i], ref_fps))
                if max_sim < args.max_sim:
                    passing.append((int(i), max_sim))
            rng.shuffle(passing)  # random choice among the nearest passing candidates avoids near-duplicate decoys
            chosen.extend(passing[: args.per_active - len(chosen)])
        used.update(i for i, _ in chosen)
        if len(chosen) < args.per_active:
            shortfalls.append({"active": active["inchikey"], "found": len(chosen)})
        for i, max_sim in chosen:
            rows.append({"smiles": pool.at[i, "smiles"], "decoy_for": active["inchikey"], "fold": int(active["fold"]),
                         "max_sim_to_openers": round(max_sim, 3), **{p: pool.at[i, p] for p in PROPS},
                         "formal_charge": int(pool.at[i, "formal_charge"])})

    decoys = pd.DataFrame(rows)
    decoys.insert(0, "decoy_id", [f"DECOY{i:05d}" for i in range(len(decoys))])
    out = DIRS["processed"] / f"kv7_decoys{args.tag}.csv"
    decoys.to_csv(out, index=False)

    quality = {"n_actives": len(actives), "n_decoys": len(decoys), "per_active_requested": args.per_active,
               "actives_with_fewer_decoys": len(shortfalls), "max_sim_cap": args.max_sim,
               "max_sim_observed": float(decoys["max_sim_to_openers"].max()) if len(decoys) else None, "properties": {}}
    print(f"\nDecoys written: {len(decoys)} ({len(shortfalls)} actives got fewer than {args.per_active}).")
    print(f"{'property':<12}{'active mean':>12}{'decoy mean':>12}{'SMD':>8}{'KS':>7}  verdict")
    worst = "PASS"
    for p in PROPS:
        a, d = actives[p].to_numpy(float), decoys[p].to_numpy(float)
        smd = (d.mean() - a.mean()) / np.sqrt((a.var() + d.var()) / 2 + 1e-9)
        ks = stats.ks_2samp(a, d).statistic
        verdict = "PASS" if abs(smd) < SMD_LIMIT and ks < KS_LIMIT else "WARN"
        worst = "WARN" if verdict == "WARN" else worst
        quality["properties"][p] = {"active_mean": float(a.mean()), "decoy_mean": float(d.mean()), "smd": float(smd), "ks": float(ks), "verdict": verdict}
        print(f"{p:<12}{a.mean():>12.2f}{d.mean():>12.2f}{smd:>8.2f}{ks:>7.2f}  {verdict}")
    quality["overall"] = worst
    (DIRS["reports"] / f"decoy_quality{args.tag}.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(f"\nGate 2.7 decoy quality: {worst}. Saved {out}")


if __name__ == "__main__":
    main()