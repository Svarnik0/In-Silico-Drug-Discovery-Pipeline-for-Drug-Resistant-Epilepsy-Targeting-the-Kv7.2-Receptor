"""Chemistry helpers shared by the HTS pipeline and the ChEMBL-track scripts.

Moved here verbatim from build_benchmark.py (standardize), bias_checks.py (describe, descriptor_table, load_table)
and locked_test.py (FROZEN_DESCRIPTORS) so the HTS scripts no longer depend on the closed ChEMBL track.
The old scripts re-import these names, so `from bias_checks import descriptor_table` etc. still works.
Do not edit FROZEN_DESCRIPTORS: it is part of the pre-declared models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdDistGeom, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from common import DIRS

RDLogger.DisableLog("rdApp.*")

REAL_NEG = ["opener_weak", "opener_inactive", "blocker"]
FROZEN_DESCRIPTORS = ["n_heavy", "aromatic_rings", "aromatic_atom_fraction", "ring_count", "fsp3", "hydrophobic_atoms", "hydrophobic_fraction",
                      "halogen_count", "heteroatom_fraction", "logp_per_heavy", "kappa1", "kappa2", "kappa3", "flex_phi", "balaban_j"]


# ----------------------------------------------------------------------------- structure standardisation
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


# ----------------------------------------------------------------------------- descriptors
def describe(mol, with_3d):
    ha = max(mol.GetNumHeavyAtoms(), 1)
    atoms = list(mol.GetAtoms())
    hyd = sum(1 for a in atoms if a.GetAtomicNum() in (9, 17, 35, 53) or
              (a.GetAtomicNum() == 6 and all(n.GetAtomicNum() in (1, 6, 9, 17, 35, 53) for n in a.GetNeighbors())))
    kappa1, kappa2, kappa3 = (rdMolDescriptors.CalcKappa1(mol), rdMolDescriptors.CalcKappa2(mol), rdMolDescriptors.CalcKappa3(mol))
    row = {
        "n_heavy": ha, "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "aromatic_atom_fraction": sum(a.GetIsAromatic() for a in atoms) / ha,
        "ring_count": rdMolDescriptors.CalcNumRings(mol), "fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "hydrophobic_atoms": hyd, "hydrophobic_fraction": hyd / ha,
        "halogen_count": sum(a.GetAtomicNum() in (9, 17, 35, 53) for a in atoms),
        "heteroatom_fraction": sum(a.GetAtomicNum() in (7, 8, 15, 16) for a in atoms) / ha,
        "logp_per_heavy": Crippen.MolLogP(mol) / ha, "kappa1": kappa1, "kappa2": kappa2, "kappa3": kappa3,
        "flex_phi": kappa1 * kappa2 / ha, "balaban_j": Descriptors.BalabanJ(mol),
        "mol_weight": Descriptors.MolWt(mol), "logp": Crippen.MolLogP(mol), "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol), "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol)}
    if with_3d:
        row.update({"rgyr_norm": np.nan, "pbf": np.nan, "asphericity": np.nan})
        try:
            with_h = Chem.AddHs(mol)
            params = rdDistGeom.ETKDGv3()
            params.randomSeed = 7
            if rdDistGeom.EmbedMolecule(with_h, params) == 0:
                row["rgyr_norm"] = rdMolDescriptors.CalcRadiusOfGyration(with_h) / ha ** (1 / 3)
                row["pbf"] = rdMolDescriptors.CalcPBF(with_h)
                row["asphericity"] = rdMolDescriptors.CalcAsphericity(with_h)
        except Exception:  # noqa: BLE001
            pass
    return row


def descriptor_table(smiles, with_3d):
    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        rows.append(describe(mol, with_3d) if mol is not None else {})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- ChEMBL benchmark table
def load_table(args):
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    decoys = pd.read_csv(DIRS["processed"] / f"kv7_decoys{args.decoys_tag}.csv")
    cluster_of = bench.set_index("inchikey")["cluster_id"] if "cluster_id" in bench else pd.Series(dtype=float)
    act, neg = bench[bench["class"] == "opener_potent"], bench[bench["class"].isin(REAL_NEG)]
    frames = [
        pd.DataFrame({"compound_id": act["inchikey"], "kind": "active", "group": "active", "fold": act["fold"], "smiles": act["smiles"],
                      "cluster": act["cluster_id"] if "cluster_id" in act else act["inchikey"]}),
        pd.DataFrame({"compound_id": decoys["decoy_id"], "kind": "decoy", "group": "decoy", "fold": decoys["fold"], "smiles": decoys["smiles"],
                      "cluster": decoys["decoy_for"].map(cluster_of).fillna(decoys["decoy_for"]) if len(cluster_of) else decoys["decoy_for"]}),
        pd.DataFrame({"compound_id": neg["inchikey"], "kind": "real_negative:" + neg["class"], "group": "real_negative", "fold": neg["fold"],
                      "smiles": neg["smiles"], "cluster": neg["cluster_id"] if "cluster_id" in neg else neg["inchikey"]})]
    df = pd.concat(frames, ignore_index=True)
    df["fold"] = df["fold"].astype(int)
    df = df[df["fold"].isin(args.folds)].reset_index(drop=True)
    df["label"] = (df["group"] == "active").astype(int)
    df["cluster"] = df["cluster"].astype(str)
    return df
