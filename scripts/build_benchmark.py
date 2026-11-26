"""
Phase 2 groundwork: turn the labeled ChEMBL data into a clean compound table for benchmarking.

Reads : data/raw/chembl/kv7_activity_raw.csv
        data/processed/kv7_assay_labels.csv        (assay-level opener / blocker labels)
Writes: data/processed/kv7_benchmark_compounds.csv
        reports/benchmark_summary.json

What it does
  1. keeps records from KCNQ2-specific assays labeled opener or blocker,
  2. converts EC50 (openers) / IC50 (blockers) to molar potency; only exact '=' values with a unit and no
     data-validity warning are treated as quantitative,
  3. standardizes structures (largest fragment, neutralize), de-duplicates by InChIKey,
  4. aggregates per compound (median pEC50, spread across measurements),
  5. assigns a class: opener_potent (pEC50 >= 5, i.e. EC50 <= 10 uM), opener_weak (measured EC50 > 10 uM),
     opener_inactive (only censored EC50 data, 'EC50 > x' with x >= 10 uM: no activation up to >= 10 uM),
     opener_qualitative (seen in opener assays, no usable potency), blocker, or conflict (opener AND blocker data),
  6. adds physchem properties (for decoy matching later), similarity to retigabine, scaffolds, and
     Butina clusters with a cluster-based 5-fold split (related compounds never straddle train/test).

Usage: python scripts/build_benchmark.py [--active-pec50 5.0] [--cluster-cutoff 0.6]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")

RETIGABINE_SMILES = "CCOC(=O)Nc1ccc(NCc2ccc(F)cc2)cc1N"  # verify against PubChem before publishing
UNIT_TO_M = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12}

_chooser = rdMolStandardize.LargestFragmentChooser()
_uncharger = rdMolStandardize.Uncharger()


def standardize(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = _chooser.choose(mol)
        mol = _uncharger.uncharge(mol)
        Chem.SanitizeMol(mol)
        return mol
    except Exception:  # noqa: BLE001
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--active-pec50", type=float, default=5.0, help="pEC50 threshold for 'potent' (5 = 10 uM)")
    parser.add_argument("--cluster-cutoff", type=float, default=0.6, help="Butina distance cutoff (1 - Tanimoto)")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    ensure_directories()
    raw = pd.read_csv(DIRS["chembl_raw"] / "kv7_activity_raw.csv", low_memory=False)
    labels = pd.read_csv(DIRS["processed"] / "kv7_assay_labels.csv")
    labels["kcnq2_specific"] = labels["kcnq2_specific"].astype(str).str.lower().eq("true")
    keep = labels[labels["kcnq2_specific"] & labels["manual_label"].isin(["opener", "blocker"])]
    df = raw.merge(keep[["assay_chembl_id", "manual_label", "label_confidence"]], on="assay_chembl_id", how="inner")
    print(f"Records in labeled KCNQ2-specific opener/blocker assays: {len(df)}")

    # --- standardize structures once per unique SMILES
    std = {}
    for smiles in df["canonical_smiles"].dropna().unique():
        mol = standardize(smiles)
        std[smiles] = (Chem.MolToSmiles(mol), inchi.MolToInchiKey(mol), mol) if mol is not None else None
    failed = [s for s, v in std.items() if v is None]
    df = df[df["canonical_smiles"].map(lambda s: std.get(s) is not None)].copy()
    df["std_smiles"] = df["canonical_smiles"].map(lambda s: std[s][0])
    df["inchikey"] = df["canonical_smiles"].map(lambda s: std[s][1])
    mols = {std[s][1]: std[s][2] for s in std if std[s] is not None}

    # --- quantitative potency
    df["value_M"] = pd.to_numeric(df["standard_value"], errors="coerce") * df["standard_units"].map(UNIT_TO_M)
    usable = (df["standard_relation"] == "=") & df["value_M"].gt(0) & df["data_validity_comment"].isna()
    df["p_potency"] = np.round(np.where(usable, -np.log10(df["value_M"].where(df["value_M"] > 0)), np.nan), 6)  # rounding avoids 10 uM landing at 4.999999

    opener_q = df[(df["manual_label"] == "opener") & (df["standard_type"] == "EC50") & usable]
    opener_any = df[df["manual_label"] == "opener"]
    blocker_any = df[df["manual_label"] == "blocker"]

    agg = opener_q.groupby("inchikey").agg(
        n_measurements=("p_potency", "size"), median_pEC50=("p_potency", "median"),
        spread_log=("p_potency", lambda s: s.max() - s.min()), n_assays=("assay_chembl_id", "nunique"),
        assays=("assay_chembl_id", lambda s: ";".join(sorted(set(s)))),
        from_medium_conf_assay=("label_confidence", lambda s: bool((s == "medium").any())))

    compounds = pd.DataFrame({"inchikey": sorted(set(df["inchikey"]))})
    compounds = compounds.merge(agg, on="inchikey", how="left")
    in_opener, in_blocker = set(opener_any["inchikey"]), set(blocker_any["inchikey"])
    censored = df[(df["manual_label"] == "opener") & (df["standard_type"] == "EC50")
                  & df["standard_relation"].isin([">", ">="]) & df["value_M"].ge(1e-5 * (1 - 1e-6)) & df["data_validity_comment"].isna()]
    censored_inactive = set(censored["inchikey"])

    def classify(row):
        k = row["inchikey"]
        if k in in_opener and k in in_blocker:
            return "conflict"
        if k in in_opener:
            if pd.notna(row["median_pEC50"]):
                return "opener_potent" if row["median_pEC50"] >= args.active_pec50 else "opener_weak"
            if k in censored_inactive:
                return "opener_inactive"
            return "opener_qualitative"
        return "blocker"

    compounds["class"] = compounds.apply(classify, axis=1)
    compounds["smiles"] = compounds["inchikey"].map(lambda k: Chem.MolToSmiles(mols[k]))

    # --- properties, similarity, scaffolds
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [fpgen.GetFingerprint(mols[k]) for k in compounds["inchikey"]]
    refs = {"retigabine": RETIGABINE_SMILES}
    ref_file = DIRS["ligands"] / "reference_ligands.csv"
    if ref_file.exists():  # co-crystal reference ligands: retigabine (pore site), ztz240 (voltage-sensor site)
        table = pd.read_csv(ref_file).dropna(subset=["smiles"])
        refs.update(dict(zip(table["name"], table["smiles"])))
    for name, smiles in refs.items():
        ref_fp = fpgen.GetFingerprint(Chem.MolFromSmiles(smiles))
        compounds[f"sim_to_{name}"] = DataStructs.BulkTanimotoSimilarity(ref_fp, fps)

    def site_hint(row):  # structural resemblance only; NOT proof of binding site
        pore, vsd = row.get("sim_to_retigabine", 0.0), row.get("sim_to_ztz240", 0.0)
        if max(pore, vsd) < 0.4:
            return "unassigned"
        return "pore-like" if pore > vsd else "vsd-like"

    compounds["site_hint"] = compounds.apply(site_hint, axis=1)
    ms = [mols[k] for k in compounds["inchikey"]]
    compounds["heavy_atoms"] = [m.GetNumHeavyAtoms() for m in ms]
    compounds["mol_weight"] = [Descriptors.MolWt(m) for m in ms]
    compounds["logp"] = [Crippen.MolLogP(m) for m in ms]
    compounds["tpsa"] = [rdMolDescriptors.CalcTPSA(m) for m in ms]
    compounds["hbd"] = [rdMolDescriptors.CalcNumHBD(m) for m in ms]
    compounds["hba"] = [rdMolDescriptors.CalcNumHBA(m) for m in ms]
    compounds["rot_bonds"] = [rdMolDescriptors.CalcNumRotatableBonds(m) for m in ms]
    compounds["formal_charge"] = [Chem.GetFormalCharge(m) for m in ms]
    compounds["murcko_scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in ms]

    # --- Butina clusters + cluster-based folds
    distances = []
    for i in range(1, len(fps)):
        distances.extend(1.0 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    clusters = Butina.ClusterData(distances, len(fps), args.cluster_cutoff, isDistData=True)
    cluster_id = np.zeros(len(fps), dtype=int)
    fold = np.zeros(len(fps), dtype=int)
    potent_flag = (compounds["class"] == "opener_potent").to_numpy()
    n_potent, n_all = [0] * args.folds, [0] * args.folds
    # balance folds on the number of POTENT ACTIVES first (they are what the benchmark measures), then on size
    ordered = sorted(clusters, key=lambda m: (-int(potent_flag[list(m)].sum()), -len(m)))
    for cid, members in enumerate(ordered):
        members = list(members)
        target = min(range(args.folds), key=lambda f: (n_potent[f], n_all[f]))
        for member in members:
            cluster_id[member], fold[member] = cid, target
        n_potent[target] += int(potent_flag[members].sum())
        n_all[target] += len(members)
    by_size = sorted(clusters, key=len, reverse=True)[:5]
    largest = [{"size": len(m), "n_potent": int(potent_flag[list(m)].sum())} for m in by_size]
    compounds["cluster_id"], compounds["fold"] = cluster_id, fold

    out = DIRS["processed"] / "kv7_benchmark_compounds.csv"
    compounds.round(4).to_csv(out, index=False)

    qual_keys = set(compounds.loc[compounds["class"] == "opener_qualitative", "inchikey"])
    qual = df[(df["manual_label"] == "opener") & df["inchikey"].isin(qual_keys)]
    qual_breakdown = (qual["standard_type"].astype(str) + " | relation " + qual["standard_relation"].astype(str)).value_counts().head(12).to_dict()

    eq = qual[(qual["standard_type"] == "EC50") & (qual["standard_relation"] == "=")]
    qual_eq_reasons = {"no_convertible_unit": int(eq["value_M"].isna().sum()), "has_validity_comment": int(eq["data_validity_comment"].notna().sum())}

    summary = {
        "records_used": int(len(df)), "structures_failed_standardization": len(failed),
        "unique_compounds": int(len(compounds)), "class_counts": compounds["class"].value_counts().to_dict(),
        "active_threshold_pEC50": args.active_pec50, "n_clusters": int(len(clusters)),
        "potent_per_fold": compounds[compounds["class"] == "opener_potent"]["fold"].value_counts().sort_index().to_dict(),
        "opener_qualitative_record_breakdown": qual_breakdown,
        "opener_qualitative_EC50_equal_records_unusable_because": qual_eq_reasons,
        "potent_with_high_spread_gt1.5log": int(((compounds["class"] == "opener_potent") & (compounds["spread_log"] > 1.5)).sum()),
        "potent_from_medium_conf_assays": int(((compounds["class"] == "opener_potent") & compounds["from_medium_conf_assay"].fillna(False)).sum()),
        "potent_site_hint_counts": compounds[compounds["class"] == "opener_potent"]["site_hint"].value_counts().to_dict(),
        "potent_similar_to_retigabine_ge_0.4": int(((compounds["class"] == "opener_potent") & (compounds["sim_to_retigabine"] >= 0.4)).sum()),
    }
    (DIRS["reports"] / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=int))
    print("Saved:", out)


if __name__ == "__main__":
    main()