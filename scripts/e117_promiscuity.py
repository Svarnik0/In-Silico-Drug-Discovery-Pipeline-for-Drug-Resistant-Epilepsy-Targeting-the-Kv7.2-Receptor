#!/usr/bin/env python
"""
E117 (declared in docs/experiment_log.md BEFORE it is run): issue 5, is the 2-sulfonyl-5-chloropyrimidine-4-carboxamide series a general thiol-reactive frequent hitter, and does the thiadiazole amide partner change that?
Reads data/external/pubchem/AID_2239.csv (structures + CIDs; same grouping SMARTS as E80), then asks PubChem for each compound's bioassay summary
  https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/<cid>/assaysummary/JSON   (needs internet; cached, resumable, polite 0.3 s pause)
Groups: SUL_TDA (2-sulfone, 5-Cl, thiadiazole amide; the series), SUL_OTH (sulfone, 5-Cl, other amide partner), THIO (thioether, 5-Cl, any partner), BG (random AID-2239 compounds without the core, seed fixed).
Metric per compound: active / (active + inactive) over all PubChem AIDs EXCLUDING the Kv7 screen family (2239, 2287, 2282, 2283, 2558); compounds with < 30 such tested AIDs are dropped (reported).
Readings are declared in the log before the run. Descriptive; no model, filter or default is changed.
Usage: python scripts\\e117_promiscuity.py [--n-bg 300] [--min-tested 30] [--pause 0.3] [--no-net (use the cache only)]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.stats import mannwhitneyu

from common import DIRS, ensure_directories
from pubchem_kcnq2_fetch import outcome, table

RDLogger.DisableLog("rdApp.*")
EXCL = {2239, 2287, 2282, 2283, 2558}
CORE = "O=C([NX3])c1nc({X})ncc1"
SUL = Chem.MolFromSmarts(CORE.format(X="[SX4](=O)(=O)[#6]"))
THI = Chem.MolFromSmarts(CORE.format(X="[SX2][#6]"))
ANY = Chem.MolFromSmarts(CORE.format(X="[!#1]"))
CL5 = Chem.MolFromSmarts("O=C([NX3])c1nc([!#1])ncc1Cl")
TDA = Chem.MolFromSmarts("C(=O)[NH]c1nncs1")
URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{}/assaysummary/JSON"
SEED = 2026


def parse(js):
    """-> list of (aid, outcome, name) from a PubChem assaysummary JSON"""
    t = js["Table"]
    cols = t["Columns"]["Column"]
    ia = cols.index("AID")
    io = [i for i, c in enumerate(cols) if c.lower().replace(" ", "") == "activityoutcome"][0]
    inm = cols.index("Assay Name") if "Assay Name" in cols else None
    out = []
    for r in t["Row"]:
        c = r["Cell"]
        out.append((int(c[ia]), str(c[io]).strip().lower(), c[inm] if inm is not None else ""))
    return out


def fetch(cid, cache, pause, net):
    k = str(cid)
    if k in cache:
        return cache[k]
    if not net:
        return None
    for attempt in range(4):
        try:
            r = requests.get(URL.format(cid), timeout=60)
            if r.status_code == 404:
                cache[k] = []
                return cache[k]
            if r.status_code == 200:
                cache[k] = parse(r.json())
                time.sleep(pause)
                return cache[k]
            time.sleep(2 + 3 * attempt)
        except Exception:
            time.sleep(2 + 3 * attempt)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-bg", type=int, default=300)
    ap.add_argument("--min-tested", type=int, default=30)
    ap.add_argument("--pause", type=float, default=0.3)
    ap.add_argument("--no-net", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    raw = table(2239, ext)
    raw["PUBCHEM_CID"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["PUBCHEM_CID"]).drop_duplicates("PUBCHEM_CID")
    raw["cid"] = raw["PUBCHEM_CID"].astype(int)
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    grp = {}
    nocore = []
    for cid, s in zip(raw["cid"], raw[smi_col]):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        if not m.HasSubstructMatch(ANY):
            nocore.append(cid)
            continue
        if not m.HasSubstructMatch(CL5):
            continue
        if m.HasSubstructMatch(SUL):
            grp[cid] = "SUL_TDA" if m.HasSubstructMatch(TDA) else "SUL_OTH"
        elif m.HasSubstructMatch(THI):
            grp[cid] = "THIO"
    rng = np.random.default_rng(SEED)
    for cid in rng.choice(nocore, size=min(a.n_bg, len(nocore)), replace=False):
        grp[int(cid)] = "BG"
    d = pd.DataFrame({"cid": list(grp), "group": list(grp.values())})
    print("compounds per group:", d["group"].value_counts().to_dict())
    cf = R / "e117_assaysummary_cache.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}
    rows, names = [], {}
    for i, (cid, g) in enumerate(zip(d["cid"], d["group"])):
        res = fetch(cid, cache, a.pause, not a.no_net)
        if i % 25 == 0:
            cf.write_text(json.dumps(cache))
            print(f"  fetched {i}/{len(d)}")
        if res is None:
            rows.append(dict(cid=cid, group=g, tested=np.nan, active=np.nan, frac=np.nan))
            continue
        best = {}
        for aid, o, nm in res:
            if aid in EXCL or o not in ("active", "inactive"):
                continue
            best[aid] = "active" if (o == "active" or best.get(aid) == "active") else "inactive"
        use = list(best.items())  # one outcome per AID (PubChem lists one row per tested sample; any active sample = active)
        for aid, o, nm in res:
            names[aid] = nm
        act = sum(o == "active" for _, o in use)
        rows.append(dict(cid=cid, group=g, tested=len(use), active=act, frac=act / len(use) if use else np.nan, aids=";".join(str(aid) for aid, o in use if o == "active")))
    cf.write_text(json.dumps(cache))
    t = pd.DataFrame(rows)
    t.to_csv(R / "e117_promiscuity.csv", index=False)
    miss = t["tested"].isna().sum()
    low = ((t["tested"] < a.min_tested) & t["tested"].notna()).sum()
    print(f"no summary retrieved: {miss}; dropped for < {a.min_tested} tested AIDs: {low}")
    t = t[t["tested"] >= a.min_tested]
    print("\ngroup        n  median tested  median active fraction  mean  IQR")
    med = {}
    for g in ("SUL_TDA", "SUL_OTH", "THIO", "BG"):
        x = t.loc[t["group"] == g, "frac"].to_numpy()
        med[g] = float(np.median(x)) if len(x) else np.nan
        q = np.percentile(x, [25, 75]) if len(x) else [np.nan, np.nan]
        print(f"  {g:8s} {len(x):4d}  {t.loc[t['group'] == g, 'tested'].median():6.0f}  {med[g]:.4f}  {np.mean(x) if len(x) else np.nan:.4f}  [{q[0]:.4f}, {q[1]:.4f}]")
    sul = t.loc[t["group"].isin(["SUL_TDA", "SUL_OTH"]), "frac"].to_numpy()
    ctl = t.loc[t["group"].isin(["THIO", "BG"]), "frac"].to_numpy()
    sul_med = float(np.median(sul)) if len(sul) else np.nan
    ref = max(med["THIO"], med["BG"])
    rp = np.random.default_rng(SEED)
    allv = np.r_[sul, ctl]
    obs = np.median(sul) - np.median(ctl)
    perm = [np.median(p[:len(sul)]) - np.median(p[len(sul):]) for p in (rp.permutation(allv) for _ in range(10000))]
    p1 = float((np.sum(np.array(perm) >= obs) + 1) / 10001)
    p1_ok = sul_med >= 2 * ref and p1 < 0.05 and sul_med >= 0.02
    print(f"\nP1 sulfones (SUL_TDA + SUL_OTH, n={len(sul)}) median {sul_med:.4f} vs max(THIO, BG) median {ref:.4f}; ratio {sul_med / ref if ref > 0 else float('inf'):.2f}; permutation p {p1:.4f}: {'MET (frequent-hitter behaviour)' if p1_ok else 'NOT MET'}")
    a_ = t.loc[t["group"] == "SUL_TDA", "frac"].to_numpy()
    b_ = t.loc[t["group"] == "SUL_OTH", "frac"].to_numpy()
    if len(a_) >= 5 and len(b_) >= 5:
        pu = mannwhitneyu(a_, b_).pvalue
        ratio = med["SUL_TDA"] / med["SUL_OTH"] if med["SUL_OTH"] > 0 else float("inf")
        if pu < 0.05 and ratio >= 2:
            p2 = "TDA HIGHER"
        elif pu < 0.05 and ratio <= 0.5:
            p2 = "TDA LOWER"
        else:
            p2 = "NOT DISTINGUISHABLE"
        print(f"P2 partner: median ratio SUL_TDA / SUL_OTH {ratio:.2f}, Mann-Whitney p {pu:.4f}: {p2}")
    else:
        p2 = "TOO FEW"
        print("P2 partner: too few compounds in a group (< 5)")
    print("\nREADING (as declared): " + {
        (True, "TDA HIGHER"): "R-A: sulfones are frequent hitters and the thiadiazole partner raises it (consistent with partner-boosted reactivity, E113c).",
        (True, "NOT DISTINGUISHABLE"): "R-B: sulfones are frequent hitters regardless of partner: generic warhead reactivity cannot by itself explain 18/18 vs 2/40 on Kv7.2, so a recognition step must be involved.",
        (True, "TDA LOWER"): "R-C: sulfones are frequent hitters but the Kv7.2 series is the LESS promiscuous partner: no support for reactivity as the discriminator.",
    }.get((p1_ok, p2), "R-D: no frequent-hitter behaviour (or too few data): no support for a generically thiol-reactive electrophile; weak evidence against it, since most PubChem assays are not thiol-sensitive."))
    print("\nDescriptive: the 15 AIDs in which most sulfones are active (with the THIO+BG count for comparison):")
    sc = pd.Series(";".join(t.loc[t["group"].isin(["SUL_TDA", "SUL_OTH"]), "aids"].fillna("")).split(";")).replace("", np.nan).dropna().astype(int).value_counts()
    cc = pd.Series(";".join(t.loc[t["group"].isin(["THIO", "BG"]), "aids"].fillna("")).split(";")).replace("", np.nan).dropna().astype(int).value_counts()
    for aid, k in sc.head(15).items():
        print(f"  AID {aid}: sulfones active {k}/{len(sul)}; THIO+BG active {int(cc.get(aid, 0))}/{len(ctl)}  {names.get(aid, '')[:80]}")


if __name__ == "__main__":
    main()
