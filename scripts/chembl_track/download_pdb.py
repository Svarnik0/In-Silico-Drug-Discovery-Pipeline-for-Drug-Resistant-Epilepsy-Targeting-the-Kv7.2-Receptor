"""
Download KCNQ2 cryo-EM structures from the RCSB PDB and record what each entry is.

Outputs (in data/raw/pdb/):
  <ID>.cif                    structure files
  download_manifest.csv/.json one row per entry: title, method, resolution, release date,
                              proteins (UniProt), bound small molecules, checksum, parse check

IMPORTANT: review the manifest. A PDB ID range is not guaranteed to contain only KCNQ2
entries; the 'contains_kcnq2' column tells you which ones really are.

Usage:
  python scripts/chembl_track/download_pdb.py
  python scripts/chembl_track/download_pdb.py --ids 7CR0 7CR2 7CR3
  python scripts/chembl_track/download_pdb.py --force
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import json

import pandas as pd

from common import DIRS, ensure_directories, make_session, sha256_file, utc_now_iso

try:
    import gemmi
except ImportError:  # optional but recommended
    gemmi = None

KCNQ2_UNIPROT = "O43526"
# Verified from the manifest: 7CR5 and 7CR6 are NOT KCNQ2 (antibody / Cas1-Cas2 entries).
DEFAULT_IDS = ["7CR0", "7CR1", "7CR2", "7CR3", "7CR4", "7CR7"]

FILE_URL = "https://files.rcsb.org/download/{pdb_id}.cif"
ENTRY_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
ENTITY_URL = "https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/{entity_id}"
NONPOLY_URL = "https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{pdb_id}/{entity_id}"


def fetch_json(session, url):
    response = session.get(url, timeout=60)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def collect_metadata(session, pdb_id):
    entry = fetch_json(session, ENTRY_URL.format(pdb_id=pdb_id))
    if entry is None:
        return None
    info = entry.get("rcsb_entry_info") or {}
    resolution = (info.get("resolution_combined") or [None])[0]
    exptl = entry.get("exptl") or [{}]
    entity_ids = (entry.get("rcsb_entry_container_identifiers") or {}).get("polymer_entity_ids") or []

    descriptions, uniprots = [], set()
    for entity_id in entity_ids:
        entity = fetch_json(session, ENTITY_URL.format(pdb_id=pdb_id, entity_id=entity_id)) or {}
        descriptions.append((entity.get("rcsb_polymer_entity") or {}).get("pdbx_description", ""))
        ids = entity.get("rcsb_polymer_entity_container_identifiers") or {}
        uniprots.update(ids.get("uniprot_ids") or [])
        for ref in ids.get("reference_sequence_identifiers") or []:
            if str(ref.get("database_name", "")).lower() == "uniprot" and ref.get("database_accession"):
                uniprots.add(ref["database_accession"])

    ligands = []
    nonpoly_ids = (entry.get("rcsb_entry_container_identifiers") or {}).get("non_polymer_entity_ids") or []
    for entity_id in nonpoly_ids:
        entity = fetch_json(session, NONPOLY_URL.format(pdb_id=pdb_id, entity_id=entity_id)) or {}
        nonpoly = entity.get("pdbx_entity_nonpoly") or {}
        ligands.append(f"{nonpoly.get('comp_id', '?')}:{nonpoly.get('name', '')}")
    if not ligands:  # fall back to the summary field
        ligands = list(info.get("nonpolymer_bound_components") or [])

    return {
        "title": (entry.get("struct") or {}).get("title"),
        "method": exptl[0].get("method"),
        "resolution_A": resolution,
        "release_date": (entry.get("rcsb_accession_info") or {}).get("initial_release_date"),
        "polymer_entities": " | ".join(d for d in descriptions if d),
        "uniprot_accessions": ";".join(sorted(uniprots)),
        "contains_kcnq2": KCNQ2_UNIPROT in uniprots,
        "bound_small_molecules": ";".join(ligands),
    }


def parse_check(path):
    """Confirm the file really parses as a structure (needs gemmi)."""
    if gemmi is None:
        return "not checked (gemmi not installed)"
    try:
        structure = gemmi.read_structure(str(path))
        n_chains = len(structure[0])
        n_atoms = sum(len(res) for chain in structure[0] for res in chain)
        return f"ok: {n_chains} chains, {n_atoms} residues/ligands"
    except Exception as error:  # noqa: BLE001
        return f"PARSE FAILED: {error}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", nargs="+", default=DEFAULT_IDS, help="PDB IDs to download")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    ensure_directories()
    out = DIRS["pdb_raw"]
    session = make_session("KCNQ2-Research-Workflow/1.1")
    rows = []

    for pdb_id in (i.upper() for i in args.ids):
        row = {"pdb_id": pdb_id, "retrieved_utc": utc_now_iso()}
        path = out / f"{pdb_id}.cif"
        try:
            metadata = collect_metadata(session, pdb_id)
            if metadata is None:
                row["status"] = "not found in RCSB"
                print(f"{pdb_id}: not found in RCSB")
                rows.append(row)
                continue
            row.update(metadata)

            if path.exists() and not args.force:
                status = "already present"
            else:
                response = session.get(FILE_URL.format(pdb_id=pdb_id), timeout=120)
                response.raise_for_status()
                if not response.content.lstrip().startswith(b"data_"):
                    raise ValueError("downloaded file does not look like mmCIF")
                path.write_bytes(response.content)
                status = "downloaded"

            row.update({
                "status": status,
                "file": str(path),
                "size_kb": round(path.stat().st_size / 1024, 1),
                "sha256": sha256_file(path),
                "parse_check": parse_check(path),
            })
            print(f"{pdb_id}: {status} | KCNQ2={row['contains_kcnq2']} | {row['method']} "
                  f"{row['resolution_A']} A | {row['title']}")
        except Exception as error:  # noqa: BLE001
            row["status"] = f"failed: {error}"
            print(f"{pdb_id}: FAILED - {error}")
        rows.append(row)

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / "download_manifest.csv", index=False)
    (out / "download_manifest.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")

    ok = manifest["status"].isin(["downloaded", "already present"]).sum()
    print(f"\nFiles available: {ok}/{len(rows)}. Manifest: {out / 'download_manifest.csv'}")
    if "contains_kcnq2" in manifest:
        not_kcnq2 = manifest[(manifest["contains_kcnq2"] == False) & manifest["status"].isin(  # noqa: E712
            ["downloaded", "already present"])]
        if len(not_kcnq2):
            print("WARNING: these entries do not list KCNQ2 (UniProt O43526); check before using:",
                  ", ".join(not_kcnq2["pdb_id"]))


if __name__ == "__main__":
    main()