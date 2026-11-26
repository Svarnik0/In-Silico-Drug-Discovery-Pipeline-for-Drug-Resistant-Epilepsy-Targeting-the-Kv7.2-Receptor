#!/usr/bin/env python
"""
E57 stage 1 (READ-ONLY, changes nothing): finds what the earlier docking work left in this project so the voltage-sensor-site docking can be re-run on the
current set-up without guessing file names. Lists receptor / structure files (7CR0/7CR1/7CR2/7CR7, pore_*, vsd_*, *.pdbqt, *.pdb), docking scripts and their
docstring heads, saved docking settings (json/yaml with a box centre), and the tools on this machine (vina, meeko, obabel, python vina).
Usage (from the project root): python scripts/find_docking_setup.py
"""
import importlib.util
import json
import re
import shutil
from pathlib import Path

root = Path(".").resolve()
skip = {".git", ".idea", "__pycache__", "venv", ".venv", "node_modules"}


def walk(p):
    for f in p.rglob("*"):
        if any(s in f.parts for s in skip):
            continue
        yield f


files = [f for f in walk(root) if f.is_file()]
pat = re.compile(r"7CR[0-9]|pore_|vsd_|receptor|\.pdbqt$|\.pdb$|\.cif$|dock|vina|box", re.I)
print(f"project root: {root}\n")
print("== structure / receptor / docking files (name match) ==")
hits = [f for f in files if pat.search(f.name) and f.suffix.lower() in (".pdbqt", ".pdb", ".cif", ".ent", ".json", ".yaml", ".yml", ".txt", ".csv", ".sdf", ".mol2")]
for f in sorted(hits)[:150]:
    print(f"  {f.relative_to(root)}  ({f.stat().st_size / 1024:.0f} KB)")
if len(hits) > 150:
    print(f"  ... {len(hits) - 150} more")

print("\n== docking-related scripts (docstring head) ==")
for f in sorted(files):
    if f.suffix == ".py" and re.search(r"dock|vina|receptor|pose|redock|pharmacophore", f.name, re.I):
        try:
            head = [ln.rstrip() for ln in f.read_text(errors="ignore").splitlines()[:14]]
        except OSError:
            continue
        print(f"\n--- {f.relative_to(root)}")
        print("\n".join(head))

print("\n== saved settings with a box centre ==")
for f in files:
    if f.suffix in (".json",) and f.stat().st_size < 2_000_000:
        try:
            t = f.read_text(errors="ignore")
        except OSError:
            continue
        if re.search(r"center|centre", t, re.I) and re.search(r"size|box|exhaust", t, re.I):
            print(f"  {f.relative_to(root)}: {t[:600].replace(chr(10), ' ')}")

print("\n== tools on this machine ==")
for t in ["vina", "vina_split", "obabel", "mk_prepare_ligand.py", "mk_prepare_receptor.py", "prepare_receptor", "adfr", "gnina", "smina"]:
    print(f"  {t:24s}: {shutil.which(t)}")
for m in ["vina", "meeko", "openbabel", "rdkit", "openmm", "pdbfixer", "MDAnalysis", "Bio"]:
    print(f"  python module {m:12s}: {'yes' if importlib.util.find_spec(m) else 'no'}")
import os
print(f"  CPU cores: {os.cpu_count()}")
