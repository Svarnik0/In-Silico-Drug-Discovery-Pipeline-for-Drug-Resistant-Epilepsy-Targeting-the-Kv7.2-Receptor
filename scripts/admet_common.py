"""
Shared pieces for Phase 3 steps 3.2 (BBB) and 3.6 (CYP): task list, features, leak-guard keys, similarity to the training set,
the CYP spot-check panel and the pre-declared thresholds (E27). Do not edit the thresholds after you have seen results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from chem_utils import standardize

RDLogger.DisableLog("rdApp.*")

# TDC dataset names (group ADME). Labels: BBB_Martins 1 = penetrates; *_Veith 1 = inhibitor.
TASKS = {"BBB": "BBB_Martins", "CYP1A2": "CYP1A2_Veith", "CYP2C9": "CYP2C9_Veith", "CYP2C19": "CYP2C19_Veith",
         "CYP2D6": "CYP2D6_Veith", "CYP3A4": "CYP3A4_Veith"}

# ---- pre-declared thresholds (E27) ----
CV_AUC_GATE = {"BBB": 0.85, "CYP1A2": 0.80, "CYP2C9": 0.80, "CYP2C19": 0.80, "CYP2D6": 0.80, "CYP3A4": 0.80}  # scaffold-grouped 5-fold, pooled OOF
ASD_BBB_RECALL_GATE = 0.85       # share of the 26 anti-seizure drugs called BBB+ (probability >= 0.5)
CYP_SPOT_GATE = 4                # of 5 known inhibitors must be called inhibitor (p >= 0.5) for their own isoform
CALL_P = 0.5
FAR_SIM = 0.40                   # max Tanimoto to the task's training set below this -> "far from training" caution (a flag, not a gate)
RULE = "TPSA <= 90, MW <= 450, HBD <= 3, no carboxylic acid"   # simple BBB rule used as the third, model-free predictor

# known CYP inhibitors for a spot check (isoform they are classic probes/inhibitors of). Structures checked by molecular weight.
CYP_PANEL = pd.DataFrame([
    ("fluvoxamine", "COCCCCC(=NOCCN)c1ccc(cc1)C(F)(F)F", "CYP1A2"),
    ("sulfaphenazole", "Nc1ccc(cc1)S(=O)(=O)Nc1ccnn1-c1ccccc1", "CYP2C9"),
    ("ticlopidine", "Clc1ccccc1CN1CCc2sccc2C1", "CYP2C19"),
    ("quinidine", "COc1ccc2nccc(C(O)C3CC4CCN3CC4C=C)c2c1", "CYP2D6"),
    ("ketoconazole", "CC(=O)N1CCN(CC1)c1ccc(OCC2COC(Cn3ccnc3)(O2)c2ccc(Cl)cc2Cl)cc1", "CYP3A4"),
], columns=["name", "smiles", "isoform"])

# What the literature says about anti-seizure drugs and CYP INHIBITION. Written from memory: verify before you cite it. Report-only, no gate.
ASD_CYP_NOTES = {"valproic_acid": "CYP2C9 (inhibitor)", "felbamate": "CYP2C19 (inhibitor)", "oxcarbazepine": "CYP2C19 (weak)",
                 "eslicarbazepine": "CYP2C19 (weak)", "topiramate": "CYP2C19 (weak)", "cenobamate": "CYP2C19 (inhibitor)"}

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
DESC_NAMES = [n for n, _ in Descriptors._descList]


def std_mol(smiles):
    return standardize(smiles)


def connectivity_key(mol):
    """InChIKey first block: same skeleton regardless of salt/stereo; used to keep reference drugs out of training."""
    from rdkit.Chem.inchi import MolToInchiKey
    try:
        return MolToInchiKey(mol).split("-")[0]
    except Exception:  # noqa: BLE001
        return None


def featurize(mols):
    """Morgan r2 counts (2048) + RDKit 2D descriptors; returns counts, desc, binary bits (uint8)."""
    counts, desc = [], []
    for m in mols:
        counts.append(_gen.GetCountFingerprintAsNumPy(m).astype(np.int16))
        try:
            d = Descriptors.CalcMolDescriptors(m)
            row = np.array([d.get(n, np.nan) for n in DESC_NAMES], dtype=np.float64)
        except Exception:  # noqa: BLE001
            row = np.full(len(DESC_NAMES), np.nan)
        row[~np.isfinite(row)] = np.nan
        row[np.abs(row) > 1e6] = np.nan
        desc.append(row.astype(np.float32))
    counts, desc = np.array(counts), np.array(desc)
    return counts, desc, (counts > 0).astype(np.uint8)


def tree_matrix(counts, desc, keep):
    return np.hstack([counts[:, keep].astype(np.float32), desc])


def scaffold(mol):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:  # noqa: BLE001
        return ""


def max_tanimoto(query_bits, train_bits, chunk=500):
    """Max Tanimoto of each query row to the training rows (binary Morgan bits)."""
    q, t = query_bits.astype(np.float32), train_bits.astype(np.float32)
    tn = t.sum(axis=1)
    out = np.zeros(len(q))
    for i in range(0, len(q), chunk):
        a = q[i:i + chunk]
        inter = a @ t.T
        union = a.sum(axis=1)[:, None] + tn[None, :] - inter
        out[i:i + chunk] = np.max(np.where(union > 0, inter / np.maximum(union, 1e-9), 0), axis=1)
    return out


def bbb_rule(mol):
    from rdkit.Chem import rdMolDescriptors
    acid = mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"))
    return bool(rdMolDescriptors.CalcTPSA(mol) <= 90 and Descriptors.MolWt(mol) <= 450 and rdMolDescriptors.CalcNumHBD(mol) <= 3 and not acid)


# =====================  Phase 3 steps 3.3-3.5 (E28)  =====================
# source: ("ADME"|"Tox") = TDC group + dataset name, ("ChEMBL") = target id fetched by fetch_efflux_chembl.py
SAFETY_TASKS = {"PGP": ("ADME", "Pgp_Broccatelli"), "HERG": ("Tox", "hERG_Karim"), "DILI": ("Tox", "DILI"),
                "ABCB1": ("ChEMBL", "CHEMBL4302"), "ABCG2": ("ChEMBL", "CHEMBL5393")}
CV_AUC_GATE.update({"PGP": 0.80, "HERG": 0.80, "DILI": 0.75, "ABCB1": 0.75, "ABCG2": 0.75})
ALL_TASKS = {**{k: ("TDC", v) for k, v in TASKS.items()}, **SAFETY_TASKS}
HERG_BLOCKER_GATE = 4                      # of 5 known blockers must be called (p >= 0.5)
EFFLUX_ACTIVE_NM, EFFLUX_INACTIVE_NM = 10_000, 30_000   # ChEMBL IC50: <= 10 uM active, >= 30 uM inactive, between = dropped
MIN_PANEL_FOR_CLAIM = 15                   # panels smaller than this are reported, never called pass/fail

# P-gp panel: label 1 = known P-gp substrate and/or inhibitor, 0 = passively absorbed, not an efflux substrate. From literature recollection (verify).
PGP_PANEL = pd.DataFrame([
    ("verapamil", "COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC", 1, "substrate+inhibitor"),
    ("loperamide", "CN(C)C(=O)C(CCN1CCC(O)(CC1)c1ccc(Cl)cc1)(c1ccccc1)c1ccccc1", 1, "substrate+inhibitor"),
    ("quinidine", "COc1ccc2nccc(C(O)C3CC4CCN3CC4C=C)c2c1", 1, "substrate+inhibitor"),
    ("colchicine", "COc1cc2c(c(OC)c1OC)-c1ccc(OC)c(=O)cc1C(NC(C)=O)CC2", 1, "substrate"),
    ("fexofenadine", "CC(C)(C(=O)O)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1", 1, "substrate"),
    ("talinolol", "CC(C)(C)NCC(O)COc1ccc(NC(=O)NC2CCCCC2)cc1", 1, "substrate"),
    ("domperidone", "O=C1Nc2ccccc2N1CCCN1CCC(CC1)n1c(=O)[nH]c2cc(Cl)ccc12", 1, "substrate"),
    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", 0, "non-substrate"),
    ("antipyrine", "CC1=CC(=O)N(N1C)c1ccccc1", 0, "non-substrate"),
    ("theophylline", "Cn1c(=O)c2[nH]cnc2n(C)c1=O", 0, "non-substrate"),
    ("propranolol", "CC(C)NCC(O)COc1cccc2ccccc12", 0, "non-substrate"),
], columns=["name", "smiles", "label", "kind"])
# BCRP panel: known BCRP substrates (1) vs passively absorbed compounds (0). Literature recollection (verify).
BCRP_PANEL = pd.DataFrame([
    ("mitoxantrone", "OCCNCCNc1ccc(NCCNCCO)c2C(=O)c3c(O)ccc(O)c3C(=O)c12", 1, "substrate"),
    ("topotecan", "CCC1(O)C(=O)OCc2c1cc1-c3nc4ccc(O)c(CN(C)C)c4cc3Cn1c2=O", 1, "substrate"),
    ("rosuvastatin", "CC(C)c1nc(nc(-c2ccc(F)cc2)c1C=CC(O)CC(O)CC(O)=O)N(C)S(C)(=O)=O", 1, "substrate"),
    ("methotrexate", "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(cc1)C(=O)NC(CCC(O)=O)C(O)=O", 1, "substrate"),
    ("sulfasalazine", "OC(=O)c1cc(ccc1O)N=Nc1ccc(cc1)S(=O)(=O)Nc1ccccn1", 1, "substrate"),
    ("nitrofurantoin", "O=C1CN(N=Cc2ccc(o2)[N+]([O-])=O)C(=O)N1", 1, "substrate"),
    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", 0, "non-substrate"),
    ("antipyrine", "CC1=CC(=O)N(N1C)c1ccccc1", 0, "non-substrate"),
    ("propranolol", "CC(C)NCC(O)COc1cccc2ccccc12", 0, "non-substrate"),
], columns=["name", "smiles", "label", "kind"])
HERG_PANEL = pd.DataFrame([
    ("terfenadine", "CC(C)(C)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1"),
    ("astemizole", "COc1ccc(CCN2CCC(CC2)Nc2nc3ccccc3n2Cc2ccc(F)cc2)cc1"),
    ("cisapride", "COC1CN(CCCOc2ccc(F)cc2)CCC1NC(=O)c1cc(Cl)c(N)cc1OC"),
    ("dofetilide", "CN(CCOc1ccc(NS(C)(=O)=O)cc1)CCc1ccc(NS(C)(=O)=O)cc1"),
    ("haloperidol", "OC1(CCN(CCCC(=O)c2ccc(F)cc2)CC1)c1ccc(Cl)cc1"),
], columns=["name", "smiles"])
DILI_ASD_POSITIVE = ["valproic_acid", "felbamate", "carbamazepine"]   # anti-seizure drugs with labelled hepatotoxicity (literature recollection, verify)


def reference_keys(asd_path):
    """Connectivity keys of everything used for validation (ASDs + CYP panel): removed from training so validation is not on seen data."""
    asd = pd.read_csv(asd_path)
    smi = (list(asd["smiles"]) + list(CYP_PANEL["smiles"]) + list(PGP_PANEL["smiles"]) + list(BCRP_PANEL["smiles"]) + list(HERG_PANEL["smiles"]))
    keys = set()
    for s in smi:
        m = Chem.MolFromSmiles(s)
        k = connectivity_key(m) if m is not None else None
        if k:
            keys.add(k)
    return keys
