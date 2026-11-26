"""Phase 0 smoke test: libraries, external tools (incl. the Windows Vina .exe) and folders."""
from __future__ import annotations

import importlib
import shutil
import subprocess
import sys

from common import DIRS, ensure_directories, find_vina

REQUIRED = ["pandas", "numpy", "requests"]
RECOMMENDED = {
    "rdkit": "molecules / fingerprints",
    "gemmi": "reading and validating structure files",
    "Bio": "Biopython, structure handling",
    "sklearn": "ML baselines (Phase 2)",
}
LATER = {
    "openmm": "molecular dynamics (Phase 4)",
    "pdbfixer": "protein preparation (before docking / MD)",
    "meeko": "ligand and receptor preparation for Vina",
    "MDAnalysis": "trajectory analysis (Phase 4)",
}
# import name -> conda-forge package (meeko is installed with pip)
CONDA_NAMES = {"sklearn": "scikit-learn", "Bio": "biopython", "MDAnalysis": "mdanalysis"}


def try_import(name):
    try:
        module = importlib.import_module(name)
        return True, getattr(module, "__version__", "")
    except ImportError:
        return False, ""


def check(modules, label):
    print(f"\n{label}")
    missing = []
    items = modules.items() if isinstance(modules, dict) else [(m, "") for m in modules]
    for name, note in items:
        ok, version = try_import(name)
        print(f"  [{'ok' if ok else 'MISSING':<7}] {name:<12} {version if ok else note}")
        if not ok:
            missing.append(name)
    return missing


print("Python:", sys.version.split()[0], "|", sys.executable)
required_missing = check(REQUIRED, "Required packages")
recommended_missing = check(RECOMMENDED, "Recommended packages (needed from Phase 1-2)")
later_missing = check(LATER, "Later-phase packages (optional for now)")

print("\nAutoDock Vina")
vina = find_vina()
if vina is None:
    print("  [MISSING] no vina executable found in <project>/vina/ or on PATH")
else:
    try:
        result = subprocess.run([str(vina), "--version"], capture_output=True, text=True, timeout=30)
        version_text = (result.stdout or result.stderr).strip().splitlines()
        print(f"  [ok     ] {vina}")
        print(f"            runs: {version_text[0] if version_text else '(no version output)'}")
    except Exception as error:  # noqa: BLE001
        print(f"  [PROBLEM] found {vina} but it did not run: {error}")
vina_py_ok, _ = try_import("vina")
print(f"  Python bindings 'vina': {'installed' if vina_py_ok else 'not installed (fine; the .exe is enough)'}")

print("\nOpenMM compute platforms")
ok, _ = try_import("openmm")
if ok:
    import openmm
    names = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    print("  available:", ", ".join(names), "(CUDA or OpenCL means GPU acceleration; CPU only is much slower)")
else:
    print("  openmm not installed")

print("\nOptional external tools on PATH")
for tool, note in {"obabel": "Open Babel (optional converter)", "gmx": "GROMACS (optional; OpenMM covers MD)"}.items():
    print(f"  [{'ok' if shutil.which(tool) else 'absent':<7}] {tool:<8} {note}")

ensure_directories()
print("\nProject folders")
for path in DIRS.values():
    print(f"  [{'ok' if path.exists() else 'MISSING':<7}] {path}")

to_install = [CONDA_NAMES.get(n, n) for n in recommended_missing + later_missing if n != "meeko"]
if to_install:
    print("\nSuggested install for the missing packages:")
    print(f"  conda install -n kcnq2_project -c conda-forge {' '.join(to_install)}")
if "meeko" in later_missing:
    print("  pip install meeko")

if required_missing:
    sys.exit("\nRequired packages are missing. Install them and rerun.")
print("\nEnvironment check finished.")