"""
Download GEO files for the Phase 1 expression datasets (series matrix, SOFT, supplementary files).

Why a directory-listing downloader: supplementary file names differ for every GEO series, so we
list what exists and download it instead of guessing names. Run inspect_geo.py afterwards to see
what you got.

Outputs: data/raw/geo/<GSE>/{matrix,soft,suppl}/...  and data/raw/geo/geo_download_manifest.csv

Usage:
  python scripts/download_geo.py                       # default Phase 1 series
  python scripts/download_geo.py --series GSE134697
  python scripts/download_geo.py --list-only           # just show what exists
  python scripts/download_geo.py --max-mb 1000         # allow bigger files (default 300 MB)
"""
from __future__ import annotations

import argparse
import re

import pandas as pd

from common import DIRS, ensure_directories, make_session, sha256_file, utc_now_iso

# GSE134697: 17 drug-resistant mTLE patients, amygdalohippocampal complex vs temporal neocortex,
#            plus 2 neurologically healthy neocortex controls (Copenhagen).
# GSE127871: TLE hippocampus, low vs high seizure frequency (5 vs 7 patients).
DEFAULT_SERIES = ["GSE134697", "GSE127871"]
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series"
SUBDIRS = ["matrix", "soft", "suppl"]


def series_stub(accession: str) -> str:
    """GSE134697 -> GSE134nnn (GEO's directory convention)."""
    return accession[:-3] + "nnn"


def list_directory(session, url):
    """Return file names in an Apache-style directory index (empty list if the folder is missing)."""
    response = session.get(url, timeout=60)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    return parse_index(response.text)


def parse_index(html: str):
    # first character must not be '?', '/' or a quote: skips sort links and the parent directory
    names = re.findall(r'href="([^"?/][^"]*)"', html)
    return [n for n in names if not n.startswith(("http:", "https:", "#"))]


def download(session, url, path, max_bytes):
    with session.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        size = int(response.headers.get("Content-Length", 0))
        if size and size > max_bytes:
            return f"skipped (too large: {size / 1e6:.0f} MB; raise --max-mb)"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                handle.write(chunk)
    return "downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", nargs="+", default=DEFAULT_SERIES)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--max-mb", type=float, default=300)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    session = make_session("KCNQ2-Phase1-GEO/1.0")
    rows = []
    for gse in args.series:
        print(f"\n=== {gse} ===")
        for sub in SUBDIRS:
            url = f"{BASE}/{series_stub(gse)}/{gse}/{sub}/"
            names = list_directory(session, url)
            print(f"{sub}/: {len(names)} file(s)")
            for name in names:
                print("   ", name)
                if args.list_only:
                    continue
                path = DIRS["geo_raw"] / gse / sub / name
                row = {"series": gse, "folder": sub, "file": name, "url": url + name, "retrieved_utc": utc_now_iso()}
                try:
                    if path.exists() and not args.force:
                        row["status"] = "already present"
                    else:
                        row["status"] = download(session, url + name, path, args.max_mb * 1e6)
                    if path.exists():
                        row["size_mb"] = round(path.stat().st_size / 1e6, 2)
                        row["sha256"] = sha256_file(path)
                except Exception as error:  # noqa: BLE001
                    row["status"] = f"failed: {error}"
                    print("      FAILED:", error)
                rows.append(row)
    if rows:
        manifest = DIRS["geo_raw"] / "geo_download_manifest.csv"
        pd.DataFrame(rows).to_csv(manifest, index=False)
        print("\nManifest:", manifest)
        print("Next: python scripts/inspect_geo.py")


if __name__ == "__main__":
    main()
