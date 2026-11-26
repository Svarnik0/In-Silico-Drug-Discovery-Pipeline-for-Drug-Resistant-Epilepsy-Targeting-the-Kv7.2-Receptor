"""
Download human KCNQ1-KCNQ5 targets and their bioactivity records from ChEMBL.

Outputs (in data/raw/chembl/):
  kcnq_targets.csv                  selected targets (with component info)
  kv7_activity_raw.csv              all activity records (nested fields stored as JSON strings)
  kv7_activity_raw.jsonl            same records, lossless
  chembl_download_manifest.json     ChEMBL release, timestamp, counts (provenance)
  cache/<target>_activities.json    per-target cache so reruns do not re-download

Usage:
  python scripts/chembl_track/download_chembl.py             # reuse cache when present
  python scripts/chembl_track/download_chembl.py --refresh   # re-download everything
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import json
import time
from urllib.parse import urljoin

import pandas as pd

from common import DIRS, ensure_directories, make_session, utc_now_iso

BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
SITE_URL = "https://www.ebi.ac.uk"

# Human KCNQ1-KCNQ5 UniProt accessions
KCNQ_ACCESSIONS = {
    "P51787": "KCNQ1",
    "O43526": "KCNQ2",
    "O43525": "KCNQ3",
    "P56696": "KCNQ4",
    "Q9NR82": "KCNQ5",
}


def get_all_pages(session, endpoint, result_key, params):
    """Follow ChEMBL pagination and return every record."""
    url = f"{BASE_URL}/{endpoint}.json"
    records = []
    first_request = True
    while url:
        response = session.get(url, params=params if first_request else None, timeout=90)
        response.raise_for_status()
        payload = response.json()
        records.extend(payload.get(result_key, []))
        meta = payload.get("page_meta", {})
        print(f"  {endpoint}: {len(records)} of {meta.get('total_count', '?')}")
        next_page = meta.get("next")
        url = urljoin(SITE_URL, next_page) if next_page else None
        first_request = False
        time.sleep(0.2)
    return records


def discover_targets(session):
    """Find human targets (single proteins AND complexes) containing KCNQ1-5.

    Searching by UniProt accession also returns protein-complex targets such as
    KCNQ2/KCNQ3, so no hard-coded ChEMBL IDs are needed.
    """
    found = {}
    for accession, gene in KCNQ_ACCESSIONS.items():
        print(f"\nSearching targets for {gene} ({accession})")
        results = get_all_pages(
            session, "target", "targets",
            {"target_components__accession": accession, "limit": 1000},
        )
        for target in results:
            found[target["target_chembl_id"]] = target

    selected, skipped = [], []
    for target in found.values():
        organism = (target.get("organism") or "").strip().lower()
        components = target.get("target_components") or []
        accessions = [c.get("accession") for c in components if c.get("accession")]
        genes = sorted({KCNQ_ACCESSIONS[a] for a in accessions if a in KCNQ_ACCESSIONS})

        if organism != "homo sapiens" or not genes:
            skipped.append((target["target_chembl_id"], target.get("pref_name"), organism))
            continue

        selected.append({
            "target_chembl_id": target["target_chembl_id"],
            "pref_name": target.get("pref_name"),
            "target_type": target.get("target_type"),
            "organism": target.get("organism"),
            "matched_kcnq_genes": ";".join(genes),
            "contains_kcnq2": "KCNQ2" in genes,
            "n_components": len(components),
            "component_accessions": ";".join(accessions),
            "target_components": json.dumps(components, ensure_ascii=False),
        })

    if skipped:
        print("\nSkipped (non-human or no KCNQ component):")
        for item in skipped:
            print("  ", item)
    if not selected:
        raise RuntimeError("No human KCNQ targets found; check the API response and filters.")

    print("\nSelected targets:")
    for t in selected:
        print(f"  {t['target_chembl_id']}  {t['target_type']:<16} {t['matched_kcnq_genes']:<14} {t['pref_name']}")
    return selected


def download_activities(session, selected, refresh):
    cache_dir = DIRS["chembl_raw"] / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_activities = []

    for index, target in enumerate(selected, start=1):
        target_id = target["target_chembl_id"]
        print(f"\n[{index}/{len(selected)}] Activities for {target_id}: {target['pref_name']}")
        cache_file = cache_dir / f"{target_id}_activities.json"

        if cache_file.exists() and not refresh:
            print("  using cache (run with --refresh to re-download)")
            activities = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            activities = get_all_pages(
                session, "activity", "activities",
                {"target_chembl_id": target_id, "limit": 1000},
            )
            cache_file.write_text(json.dumps(activities), encoding="utf-8")

        for activity in activities:
            activity["target_pref_name_download"] = target["pref_name"]
            activity["target_type_download"] = target["target_type"]
            activity["matched_kcnq_genes"] = target["matched_kcnq_genes"]
            activity["contains_kcnq2"] = target["contains_kcnq2"]
        all_activities.extend(activities)
    return all_activities


def flatten_nested(df):
    """CSV cannot hold dicts/lists; store them as JSON strings."""
    for column in df.columns:
        if df[column].map(lambda v: isinstance(v, (dict, list))).any():
            df[column] = df[column].map(
                lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
            )
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="ignore cache and re-download")
    args = parser.parse_args()

    ensure_directories()
    out = DIRS["chembl_raw"]
    session = make_session("KCNQ2-Drug-Discovery-Research/1.1")

    # Provenance: which ChEMBL release are we using?
    status = session.get(f"{BASE_URL}/status.json", timeout=60).json()
    print("ChEMBL status:", {k: status.get(k) for k in ("chembl_db_version", "chembl_release_date")})

    selected = discover_targets(session)
    pd.DataFrame(selected).to_csv(out / "kcnq_targets.csv", index=False)

    activities = download_activities(session, selected, args.refresh)
    downloaded_at = utc_now_iso()
    for activity in activities:
        activity["chembl_db_version"] = status.get("chembl_db_version")
        activity["download_timestamp_utc"] = downloaded_at

    with (out / "kv7_activity_raw.jsonl").open("w", encoding="utf-8") as handle:
        for activity in activities:
            handle.write(json.dumps(activity, ensure_ascii=False) + "\n")

    df = flatten_nested(pd.DataFrame(activities))
    df.to_csv(out / "kv7_activity_raw.csv", index=False)

    manifest = {
        "chembl_status": status,
        "downloaded_utc": downloaded_at,
        "n_targets": len(selected),
        "n_activity_records": len(df),
        "n_unique_compounds": int(df["molecule_chembl_id"].nunique()) if "molecule_chembl_id" in df else None,
        "used_cache": not args.refresh,
        "targets": [t["target_chembl_id"] for t in selected],
    }
    (out / "chembl_download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n----------------------------------------")
    print("ChEMBL download complete.")
    print(f"Targets: {manifest['n_targets']} | Activity records: {manifest['n_activity_records']} "
          f"| Unique compounds: {manifest['n_unique_compounds']}")
    print("Files written to:", out)
    print("----------------------------------------")


if __name__ == "__main__":
    main()