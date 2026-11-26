#!/usr/bin/env python
"""
E99 helper: query the public Badapple 2.0 API for the 795 P / H_art structures and write reports/badapple_output.csv for scripts/badapple_eval.py.
Route (from the Badapple2-API repository page; the live public root is NOT verified from the sandbox, so --probe first): GET <base-url>/compound_search/get_associated_scaffolds with query parameters SMILES, database=badapple2, max_rings=5; the response is JSON keyed by input SMILES, each value a list of scaffold objects with a lowercase 'pscore' (null if the scaffold has no promiscuity data) plus counts. Public-instance guidance: moderate use, under 10,000 compounds per day (795 here).
Compound score (fixed in the log before any output exists): the MAXIMUM pscore over the scaffolds returned for that compound; a compound with no scaffold carrying a pscore has a missing score (counted against coverage, never filled here).
Usage: python scripts/badapple_fetch.py --probe          (one compound, prints the raw response)
       python scripts/badapple_fetch.py                  (all compounds; resumable, raw responses cached in reports/e99_badapple_cache/)
Then:  python scripts/badapple_eval.py --scores reports/badapple_output.csv --score-col pscore_max
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from common import DIRS, ensure_directories

BASE = "https://chiltepin.health.unm.edu/badapple2/api/v1"
ENDPOINT = "compound_search/get_associated_scaffolds"
RETRIES = 4


def request_json(url):
    last = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KCNQ2-research/1.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 422):
                body = e.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"HTTP {e.code}: {body}") from e
            last = e
        except Exception as e:
            last = e
        if attempt < RETRIES - 1:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"request failed after {RETRIES} attempts: {last}")


def scaffolds_of(js, smi):
    """the list of scaffold objects for one input SMILES, whatever the wrapper"""
    if isinstance(js, list):
        return js
    if isinstance(js, dict):
        if smi in js:
            return js[smi]
        for key in ("result", "results", "data"):
            if key in js:
                return scaffolds_of(js[key], smi)
        if len(js) == 1:
            return next(iter(js.values()))
    return []


def score_of(scafs):
    ps = []
    for s in scafs if isinstance(scafs, list) else []:
        v = s.get("pscore") if isinstance(s, dict) else None
        try:
            if v is not None and np.isfinite(float(v)):
                ps.append(float(v))
        except (TypeError, ValueError):
            pass
    return (max(ps) if ps else np.nan), len(scafs) if isinstance(scafs, list) else 0, len(ps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--endpoint", default=ENDPOINT)
    ap.add_argument("--database", default="badapple2")
    ap.add_argument("--max-rings", type=int, default=5)
    ap.add_argument("--pause", type=float, default=0.3)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    cache = R / "e99_badapple_cache"
    cache.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(a.input or (R / "e84_retested_for_upload.csv"))

    def url_for(smi):
        q = urllib.parse.urlencode({"SMILES": smi, "database": a.database, "max_rings": a.max_rings})
        return f"{a.base_url.rstrip('/')}/{a.endpoint.strip('/')}?{q}"

    if a.probe:
        smi = g["smi"].iloc[0]
        print("GET", url_for(smi))
        js = request_json(url_for(smi))
        print(json.dumps(js, indent=1)[:3000])
        sc, n, npx = score_of(scaffolds_of(js, smi))
        print(f"\nparsed: scaffolds {n}, with pscore {npx}, compound score (max pscore) {sc}")
        print("If the structure above does not match the parser (keyed by SMILES -> list of scaffolds with 'pscore'), send it to me before running the full set.")
        return
    rows = []
    for i, r in g.iterrows():
        smi = r["smi"]
        f = cache / (hashlib.md5(smi.encode()).hexdigest() + ".json")
        status = "ok"
        if f.exists():
            js = json.loads(f.read_text())
        else:
            try:
                js = request_json(url_for(smi))
                f.write_text(json.dumps(js))
            except RuntimeError as e:
                js, status = None, f"error: {e}"
            time.sleep(a.pause)
        sc, n, npx = score_of(scaffolds_of(js, smi)) if js is not None else (np.nan, 0, 0)
        rows.append({"id": r["id"], "group": r.get("group"), "smi": smi, "pscore_max": sc, "n_scaffolds": n, "n_with_pscore": npx, "status": status})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(g)} done; with a score so far {int(np.isfinite([x['pscore_max'] for x in rows]).sum())}")
    out = pd.DataFrame(rows)
    path = a.output or (R / "badapple_output.csv")
    out.to_csv(path, index=False)
    print(f"\nwrote {path}: {len(out)} compounds; with a compound score {int(out['pscore_max'].notna().sum())} ({100 * out['pscore_max'].notna().mean():.0f} %); request errors {int(out['status'].str.startswith('error').sum())}")
    print(out.groupby("group")["pscore_max"].agg(["count", "size", "median"]).to_string())


if __name__ == "__main__":
    main()
