"""Shared paths and helpers for the KCNQ2 / drug-resistant epilepsy in silico project."""
from __future__ import annotations

import datetime as dt
import hashlib
import shutil
import sys
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Windows consoles often default to a legacy code page; avoid UnicodeEncodeError on print().
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

PROJECT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_DIR / "scripts"

DIRS = {
    "pdb_raw": PROJECT_DIR / "data" / "raw" / "pdb",
    "chembl_raw": PROJECT_DIR / "data" / "raw" / "chembl",
    "geo_raw": PROJECT_DIR / "data" / "raw" / "geo",
    "processed": PROJECT_DIR / "data" / "processed",
    "ligands": PROJECT_DIR / "ligands",
    "docking_receptors": PROJECT_DIR / "docking" / "receptors",
    "docking_results": PROJECT_DIR / "docking" / "results",
    "sim_inputs": PROJECT_DIR / "simulations" / "inputs",
    "sim_results": PROJECT_DIR / "simulations" / "results",
    "logs": PROJECT_DIR / "logs",
    "reports": PROJECT_DIR / "reports",
}


def ensure_directories() -> None:
    """Create every project directory if it does not exist yet."""
    for path in DIRS.values():
        path.mkdir(parents=True, exist_ok=True)


def make_session(user_agent: str) -> requests.Session:
    """requests.Session that retries transient failures (timeouts, 429, 5xx)."""
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_vina() -> Path | None:
    """Locate AutoDock Vina: project 'vina/' folder first (Windows .exe), then PATH.

    Docking scripts should call this and run the result with subprocess, e.g.
        subprocess.run([str(find_vina()), "--receptor", ..., "--ligand", ..., "--out", ...])
    """
    vina_dir = PROJECT_DIR / "vina"
    candidates = [vina_dir / "vina.exe", vina_dir / "vina"]
    if vina_dir.exists():
        candidates += sorted(vina_dir.glob("vina*.exe"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = shutil.which("vina")
    return Path(found) if found else None