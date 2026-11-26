#!/usr/bin/env python
"""
E56 (descriptive, DEV rows only, no model): discover PubChem assays annotated to KCNQ1-5 and ask which of them separate HTS positives from negatives,
beyond the assays E32 already looked at. Locked rows are never read.
Steps: (1) PUG REST lists AIDs per gene symbol KCNQ1..KCNQ5; (2) for each AID the tested and active CIDs are downloaded; (3) among DEV rows, active/tested in
positives vs negatives, Fisher test, Bonferroni over the number of assays with >= 10 tested positives; (4) reported: rate in positives, rate in negatives, odds ratio.
Needs internet on YOUR machine. Usage: python scripts/pubchem_kcnq_assays.py   (resumable; cache reports/pubchem_kcnq_cache.json)
Output: reports/pubchem_kcnq_assays.csv and a printed table.
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests
from scipy.stats import fisher_exact

from common import DIRS

R = DIRS["reports"]
P = DIRS["processed"] if "processed" in DIRS else Path("data/processed")
sp = pd.read_csv(Path(P) / "hts_split.csv")
cid_col = next((c for c in sp.columns if c.lower() in ("cid", "pubchem_cid")), None)
split_col = next((c for c in sp.columns if c.lower() in ("split", "set", "partition", "subset")), None)
if cid_col is None or split_col is None or "label" not in sp.columns:
    raise SystemExit(f"Cannot find cid / split / label columns in hts_split.csv. Columns: {list(sp.columns)}. Send me this line.")
print(f"columns used: cid={cid_col}, split={split_col}; split values {sp[split_col].unique().tolist()}")
dev_vals = [v for v in sp[split_col].unique() if str(v).lower() in ("dev", "development", "train", "training")]
if not dev_vals:
    raise SystemExit(f"No dev value among {sp[split_col].unique().tolist()}; send me this line.")
dev = sp[sp[split_col].isin(dev_vals)].dropna(subset=[cid_col]).copy()
dev[cid_col] = dev[cid_col].astype(int)
pos = set(dev.loc[dev["label"] == 1, cid_col])
neg = set(dev.loc[dev["label"] == 0, cid_col])
print(f"dev rows {len(dev)}: positives {len(pos)}, negatives {len(neg)}")

KNOWN = {2239, 2287, 2603, 2558, 2648, 1511, 720551, 602410, 1672, 488922, 2156, 2642}  # already read in E32 / earlier (from the log)
cache_p = Path(R / "pubchem_kcnq_cache.json")
cache = json.loads(cache_p.read_text()) if cache_p.exists() else {"aids": {}, "cids": {}}
BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


def get(url, text=True):
    for _ in range(3):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 200:
                return r.text if text else r.json()
            if r.status_code in (400, 404):
                return ""
        except requests.RequestException:
            pass
        time.sleep(3)
    return None


aids = {}
for g in ["KCNQ1", "KCNQ2", "KCNQ3", "KCNQ4", "KCNQ5"]:
    t = get(f"{BASE}/assay/target/genesymbol/{g}/aids/TXT")
    if t:
        for a in t.split():
            aids.setdefault(int(a), []).append(g)
    time.sleep(0.3)
for a in sorted(KNOWN):                       # re-test the assays E32 already read, on the same current dev rows
    aids.setdefault(a, []).append("E32-list")
print(f"{len(aids)} AIDs (KCNQ1-5 annotated plus the {len(KNOWN)} assays read before)")

rows = []
for n, (a, genes) in enumerate(sorted(aids.items())):
    key = str(a)
    if key not in cache["cids"]:
        act = get(f"{BASE}/assay/aid/{a}/cids/TXT?cids_type=active")
        allc = get(f"{BASE}/assay/aid/{a}/cids/TXT?cids_type=all")
        if act is None or allc is None:
            print(f"  AID {a}: download failed, rerun to retry")
            continue
        cache["cids"][key] = {"active": [int(x) for x in act.split()], "all": [int(x) for x in allc.split()]}
        if n % 10 == 0:
            cache_p.write_text(json.dumps(cache))
        time.sleep(0.4)
    c = cache["cids"][key]
    act, tested = set(c["active"]), set(c["all"])
    tp, tn = len(pos & tested), len(neg & tested)
    ap, an = len(pos & act), len(neg & act)
    if tp >= 10 and tn >= 10:
        orr, p = fisher_exact([[ap, tp - ap], [an, tn - an]])
    else:
        orr, p = float("nan"), float("nan")
    rows.append({"aid": a, "genes": ",".join(genes), "known": a in KNOWN, "tested_pos": tp, "active_pos": ap, "rate_pos": ap / tp if tp else float("nan"),
                 "tested_neg": tn, "active_neg": an, "rate_neg": an / tn if tn else float("nan"), "odds_ratio": orr, "p": p})
cache_p.write_text(json.dumps(cache))

df = pd.DataFrame(rows)
m = int(df["p"].notna().sum())
df["bonferroni_p"] = (df["p"] * m).clip(upper=1.0)
df = df.sort_values("p")
df.to_csv(R / "pubchem_kcnq_assays.csv", index=False)
print(f"\nassays with >= 10 tested positives and >= 10 tested negatives: {m}; Bonferroni threshold 0.05/{m} = {0.05 / max(m, 1):.2g}")
cols = ["aid", "genes", "known", "tested_pos", "active_pos", "rate_pos", "tested_neg", "active_neg", "rate_neg", "odds_ratio", "bonferroni_p"]
print(df[df["p"].notna()][cols].head(30).to_string(index=False, float_format=lambda x: f"{x:.3g}"))
print("\nNEW assays (not in the known list) with Bonferroni p < 0.05:")
new = df[(~df["known"]) & (df["bonferroni_p"] < 0.05)]
print(new[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}") if len(new) else "  none")
print("\nSaved reports/pubchem_kcnq_assays.csv")
