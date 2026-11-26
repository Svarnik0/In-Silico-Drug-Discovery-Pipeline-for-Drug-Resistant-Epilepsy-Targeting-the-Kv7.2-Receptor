#!/usr/bin/env python
"""
Download the PubChem KCNQ2 potentiator HTS data for the HTS validation (docs/experiment_log.md, "FROZEN HTS plan").

Step 1 (always first): python scripts/download_pubchem_hts.py --describe
    Prints name, source, target and description of AID 2239, 2287, 2603 (and 2258, 2558) and counts the active / inactive
    compound lists. READ IT and check it matches the frozen plan (gate H.1) before step 2. Nothing is analysed here.
Step 2: python scripts/download_pubchem_hts.py --download [--n-inactives 10000] [--seed 0]
    Takes ALL compounds active in AID 2239 plus a random sample of inactives, fetches SMILES and InChIKey from PubChem,
    and writes data/processed/pubchem_hts_compounds.csv with columns
      cid, inchikey, smiles, primary (active/inactive), conf_2287, conf_2603 and conf_2558 (active / inactive / untested),
      weight (1 for actives; total inactives / sampled inactives for inactives, used to restore the true prevalence).
Raw CID lists go to data/raw/pubchem/. PubChem asks for at most 5 requests per second; this script uses about 3.
"""
from __future__ import annotations

import argparse
import io
import json
import time

import numpy as np
import pandas as pd

from common import DIRS, ensure_directories, make_session, sha256_file

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PRIMARY, CONFIRM = 2239, [2287, 2603, 2558]
DESCRIBE = [2239, 2287, 2603, 2258, 2558]
PAUSE = 0.35
RAW = DIRS["chembl_raw"].parent / "pubchem"


def get_text(session, url, **kw):
    time.sleep(PAUSE)
    r = session.get(url, timeout=120, **kw)
    r.raise_for_status()
    return r.text


def cid_list(session, aid, kind):
    """CIDs recorded as active / inactive in an AID; cached on disk."""
    path = RAW / f"aid{aid}_{kind}_cids.txt"
    if not path.exists():
        text = get_text(session, f"{BASE}/assay/aid/{aid}/cids/TXT", params={"cids_type": kind})
        path.write_text(text, encoding="utf-8")
    return [int(x) for x in path.read_text(encoding="utf-8").split() if x.strip().isdigit()]


def describe(session):
    for aid in DESCRIBE:
        print(f"\n===== AID {aid} =====")
        try:
            raw = json.loads(get_text(session, f"{BASE}/assay/aid/{aid}/summary/JSON"))
            (RAW / f"aid{aid}_summary.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")
            item = raw["AssaySummaries"]["AssaySummary"][0]
            for key, value in item.items():
                if isinstance(value, (str, int, float)) and str(value).strip():
                    text = str(value).replace("\n", " ")
                    print(f"  {key}: {text[:500]}{' ...' if len(text) > 500 else ''}")
        except Exception as exc:  # keep going: counts below are still useful
            print(f"  summary unavailable ({exc})")
        try:
            a, i = cid_list(session, aid, "active"), cid_list(session, aid, "inactive")
            print(f"  compound lists: {len(a)} active, {len(i)} inactive CIDs (hit rate {len(a) / max(1, len(a) + len(i)):.2%})")
        except Exception as exc:
            print(f"  active/inactive lists unavailable ({exc})")
    print("\nCheck: AID 2239 should be the primary KCNQ2 potentiator screen (hundreds of thousands tested), AID 2287 and 2603 "
          "confirmatory for it. If anything differs from docs/experiment_log.md, tell me before running --download.")


def fetch_properties(session, cids, batch=300):
    frames = []
    for start in range(0, len(cids), batch):
        chunk = cids[start:start + batch]
        text = None
        for props in ("SMILES,InChIKey", "CanonicalSMILES,InChIKey"):
            time.sleep(PAUSE)
            r = session.post(f"{BASE}/compound/cid/property/{props}/CSV", data={"cid": ",".join(map(str, chunk))}, timeout=180)
            if r.ok:
                text = r.text
                break
        if text is None:
            print(f"  batch starting at {start}: PubChem refused; skipped")
            continue
        t = pd.read_csv(io.StringIO(text))
        smi = next((c for c in t.columns if "SMILES" in c.upper()), None)
        if smi is None or "InChIKey" not in t.columns:
            print(f"  batch starting at {start}: unexpected columns {list(t.columns)}; skipped")
            continue
        frames.append(t.rename(columns={smi: "smiles", "CID": "cid", "InChIKey": "inchikey"})[["cid", "inchikey", "smiles"]])
        if (start // batch) % 10 == 0:
            print(f"  fetched {min(start + batch, len(cids))}/{len(cids)}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["cid", "inchikey", "smiles"])


def build_table(session, n_inactives, seed):
    actives, inactives = cid_list(session, PRIMARY, "active"), cid_list(session, PRIMARY, "inactive")
    if not actives or not inactives:
        raise SystemExit("No active or inactive CIDs for AID 2239. Run --describe and send me the output.")
    rng = np.random.default_rng(seed)
    n = min(n_inactives, len(inactives))
    sample = sorted(rng.choice(inactives, n, replace=False).tolist())
    print(f"AID {PRIMARY}: {len(actives)} actives (all kept), {len(inactives)} inactives, sampling {n}.")
    props = fetch_properties(session, actives + sample)
    table = props.drop_duplicates("cid")
    table["primary"] = np.where(table["cid"].isin(set(actives)), "active", "inactive")
    for aid in CONFIRM:
        act, ina = set(cid_list(session, aid, "active")), set(cid_list(session, aid, "inactive"))
        table[f"conf_{aid}"] = np.where(table["cid"].isin(act), "active", np.where(table["cid"].isin(ina), "inactive", "untested"))
    table["weight"] = np.where(table["primary"] == "active", 1.0, len(inactives) / max(1, (table["primary"] == "inactive").sum()))
    return table.dropna(subset=["smiles"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--n-inactives", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not (args.describe or args.download):
        print(__doc__)
        raise SystemExit("Choose --describe first, then --download.")
    ensure_directories()
    RAW.mkdir(parents=True, exist_ok=True)
    session = make_session("kcnq2-epilepsy-project (academic research)")
    if args.describe:
        describe(session)
    if args.download:
        table = build_table(session, args.n_inactives, args.seed)
        out = DIRS["processed"] / "pubchem_hts_compounds.csv"
        table.to_csv(out, index=False)
        print(f"\nSaved {out} ({len(table)} compounds; sha256 {sha256_file(out)[:16]}...)")
        print(table.groupby(["primary", "conf_2287", "conf_2558"]).size().to_string())


if __name__ == "__main__":
    main()