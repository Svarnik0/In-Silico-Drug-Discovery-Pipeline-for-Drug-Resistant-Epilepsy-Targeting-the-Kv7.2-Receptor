"""Shared docking helpers: ligand preparation (RDKit + Meeko), the Vina runner, and pose RMSD."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import json
import re
import subprocess
import time
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDistGeom, rdMolAlign

from common import DIRS

RDLogger.DisableLog("rdApp.*")
RESULT_RE = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")


def load_box(site):
    return json.loads((DIRS["docking_receptors"] / f"{site}_box.json").read_text(encoding="utf-8"))


def receptor_pdbqt(site):
    path = DIRS["docking_receptors"] / f"{site}_receptor.pdbqt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python main.py --steps protonate pdbqt")
    return path


def prepare_ligand_pdbqt(smiles, out_path, seed=7):
    """SMILES -> random-start 3D conformer -> Meeko PDBQT. Returns (ok, message)."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return False, "invalid SMILES"
    mol = Chem.AddHs(mol)
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = int(seed)
    if rdDistGeom.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if rdDistGeom.EmbedMolecule(mol, params) != 0:
            return False, "3D embedding failed"

    # Check whether MMFF parameters are available for this molecule
    try:
        if not AllChem.MMFFHasAllMoleculeParams(mol):
            print(
                f"WARNING: MMFF parameters unavailable for "
                f"ligand {out_path.name}; using embedded geometry."
            )
        else:
            status = AllChem.MMFFOptimizeMolecule(
                mol,
                maxIters=500
            )

            if status == 0:
                print(f"MMFF optimization converged: {out_path.name}")

            elif status == 1:
                print(
                    f"WARNING: MMFF optimization reached maximum iterations "
                    f"for {out_path.name}; using final geometry."
                )

            else:
                print(
                    f"WARNING: MMFF optimization returned status {status} "
                    f"for {out_path.name}."
                )

    except Exception as exc:
        print(
            f"WARNING: MMFF optimization failed for "
            f"{out_path.name}: {exc}"
        )

    try:
        setups = MoleculePreparation().prepare(mol)
        pdbqt, ok, error = PDBQTWriterLegacy.write_string(setups[0])
    except Exception as exc:  # noqa: BLE001
        return False, f"Meeko failed: {exc}"
    if not ok:
        return False, str(error)
    Path(out_path).write_text(pdbqt, encoding="utf-8")
    return True, ""


def parse_vina_scores(pdbqt_path):
    path = Path(pdbqt_path)
    if not path.exists():
        return []
    return [float(x) for x in RESULT_RE.findall(path.read_text(encoding="utf-8", errors="replace"))]


def run_vina(vina_exe, receptor, ligand, box, out_path, exhaustiveness=8, cpu=1, seed=1,
             num_modes=9, energy_range=3, timeout=3600):
    """Run one Vina job. Returns dict(ok, scores, seconds, message)."""
    cx, cy, cz = box["center"]
    sx, sy, sz = box["size"]
    command = [str(vina_exe), "--receptor", str(receptor), "--ligand", str(ligand),
               "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
               "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
               "--exhaustiveness", str(exhaustiveness), "--cpu", str(cpu), "--seed", str(seed),
               "--num_modes", str(num_modes), "--energy_range", str(energy_range), "--out", str(out_path)]
    start = time.time()
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "scores": [], "seconds": time.time() - start, "message": "timeout"}
    scores = parse_vina_scores(out_path)
    ok = result.returncode == 0 and bool(scores)
    message = "" if ok else (result.stderr or result.stdout or "no poses")[-300:].replace("\n", " ")
    return {"ok": ok, "scores": scores, "seconds": time.time() - start, "message": message}


def build_reference_mol(ref_pdb, template_smiles):
    """Crystal ligand (PDB, no bond orders) -> RDKit mol with correct bonds, using the SMILES as template."""
    ref = Chem.MolFromPDBFile(str(ref_pdb), removeHs=True)
    if ref is None:
        raise ValueError(f"could not read {ref_pdb}")
    template = Chem.MolFromSmiles(template_smiles)
    try:
        return AllChem.AssignBondOrdersFromTemplate(template, ref)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"template SMILES does not match the crystal ligand ({exc})") from exc


def pose_rmsds(pose_pdbqt, reference_mol):
    """Symmetry-aware heavy-atom RMSD (no re-alignment) of every Vina pose to the crystal ligand."""
    from meeko import PDBQTMolecule, RDKitMolCreate
    text = Path(pose_pdbqt).read_text(encoding="utf-8", errors="replace")
    molecule = PDBQTMolecule(text, is_dlg=False, skip_typing=True)
    mols = RDKitMolCreate.from_pdbqt_mol(molecule)
    if not mols or mols[0] is None:
        return []
    probe = Chem.RemoveHs(mols[0])
    reference = Chem.RemoveHs(reference_mol)
    return [float(rdMolAlign.CalcRMS(probe, reference, prbId=i)) for i in range(probe.GetNumConformers())]
