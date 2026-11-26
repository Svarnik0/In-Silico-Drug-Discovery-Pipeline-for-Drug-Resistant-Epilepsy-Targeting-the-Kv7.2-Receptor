#!/usr/bin/env python
"""
E117b (declared in docs/experiment_log.md BEFORE it is run): are the sulfonylpyrimidine sulfones frequent hitters in CELL-FREE (biochemical) PubChem assays, or only in cell-based ones? Re-uses the E117 cache and group table, no internet.
Reads reports/e117_assaysummary_cache.json and reports/e117_promiscuity.csv (cid, group). Assay class from the assay NAME by fixed regular expressions (below, declared before the run):
  CELL  : cell|reporter|viability|cytotox|proliferat|phenotyp|promoter|zebrafish|bacteri|growth|organism|in cells
  BIOCH : (if not CELL) biochemical|enzym|cell-free|in vitro|recombinant|purified|binding|interaction|kinase|protease|phosphatase|reductase|peroxiredoxin|dehydrogenase|hydrolase|esterase|deacetylase|demethylase|polymerase|ligase|helicase|isomerase|synthase
  else UNCLASSIFIED (excluded). THIOL (descriptive subset of BIOCH): cysteine|caspase|cathepsin|papain|phosphatase|PTP|cdc25|peroxiredoxin|thioredoxin|glutaredoxin|deubiquitin|USP|UCH|sortase|GAPDH|reductase
Usage: python scripts\\e117b_cellfree.py [--min-tested 10]
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import DIRS

EXCL = {2239, 2287, 2282, 2283, 2558}
CELL = re.compile(r"cell|reporter|viability|cytotox|proliferat|phenotyp|promoter|zebrafish|bacteri|growth|organism|in cells", re.I)
BIOCH = re.compile(r"biochemical|enzym|cell-free|in vitro|recombinant|purified|binding|interaction|kinase|protease|phosphatase|reductase|peroxiredoxin|dehydrogenase|hydrolase|esterase|deacetylase|demethylase|polymerase|ligase|helicase|isomerase|synthase", re.I)
THIOL = re.compile(r"cysteine|caspase|cathepsin|papain|phosphatase|\bPTP|cdc25|peroxiredoxin|thioredoxin|glutaredoxin|deubiquitin|\bUSP|\bUCH|sortase|GAPDH|reductase", re.I)
SEED = 2026


def klass(name):
    if CELL.search(name or ""):
        return "CELL"
    if BIOCH.search(name or ""):
        return "BIOCH"
    return "UNCL"


def analyse(t, label, min_tested, rng):
    t = t[t["tested"] >= min_tested]
    med = {g: (float(np.median(t.loc[t["group"] == g, "frac"])) if (t["group"] == g).any() else np.nan) for g in ("SUL_TDA", "SUL_OTH", "THIO", "BG")}
    print(f"\n-- {label}: compounds kept (>= {min_tested} tested AIDs): " + ", ".join(f"{g} {int((t['group'] == g).sum())}" for g in med))
    for g in med:
        x = t.loc[t["group"] == g]
        print(f"   {g:8s} median tested {x['tested'].median():5.0f}  median active fraction {med[g]:.4f}  mean {x['frac'].mean():.4f}")
    sul = t.loc[t["group"].isin(["SUL_TDA", "SUL_OTH"]), "frac"].to_numpy()
    ctl = t.loc[t["group"].isin(["THIO", "BG"]), "frac"].to_numpy()
    if len(sul) < 10 or len(ctl) < 10:
        print("   too few compounds: INCONCLUSIVE")
        return None
    sm, ref = float(np.median(sul)), max(med["THIO"], med["BG"])
    allv = np.r_[sul, ctl]
    obs = np.median(sul) - np.median(ctl)
    p = float((sum(np.median(q[:len(sul)]) - np.median(q[len(sul):]) >= obs for q in (rng.permutation(allv) for _ in range(10000))) + 1) / 10001)
    met = sm >= 2 * ref and sm >= 0.02 and p < 0.05
    print(f"   sulfones median {sm:.4f} vs max(THIO, BG) {ref:.4f}; ratio {sm / ref if ref > 0 else float('inf'):.2f}; permutation p {p:.4f}: {'MET' if met else 'NOT MET'}")
    a_, b_ = t.loc[t["group"] == "SUL_TDA", "frac"].to_numpy(), t.loc[t["group"] == "SUL_OTH", "frac"].to_numpy()
    part = "TOO FEW"
    if len(a_) >= 5 and len(b_) >= 5:
        pu = mannwhitneyu(a_, b_).pvalue
        r = med["SUL_TDA"] / med["SUL_OTH"] if med["SUL_OTH"] > 0 else float("inf")
        part = "TDA HIGHER" if (pu < 0.05 and r >= 2) else "TDA LOWER" if (pu < 0.05 and r <= 0.5) else "NOT DISTINGUISHABLE"
        print(f"   partner: TDA/OTH ratio {r:.2f}, Mann-Whitney p {pu:.4f}: {part}")
    return met, part


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-tested", type=int, default=10)
    a = ap.parse_args()
    R = DIRS["reports"]
    cache = json.loads((R / "e117_assaysummary_cache.json").read_text())
    g = pd.read_csv(R / "e117_promiscuity.csv")[["cid", "group"]]
    rng = np.random.default_rng(SEED)
    cls_count = {"CELL": set(), "BIOCH": set(), "UNCL": set()}
    names = {}
    per = {}
    for cid in g["cid"]:
        best = {}
        for aid, o, nm in cache.get(str(cid), []):
            if aid in EXCL or o not in ("active", "inactive"):
                continue
            best[aid] = "active" if (o == "active" or best.get(aid) == "active") else "inactive"
            names[aid] = nm
        per[cid] = best
    for aid, nm in names.items():
        cls_count[klass(nm)].add(aid)
    tot = len(names)
    print(f"distinct AIDs seen: {tot}; CELL {len(cls_count['CELL'])}, BIOCH {len(cls_count['BIOCH'])}, UNCLASSIFIED {len(cls_count['UNCL'])} ({100 * len(cls_count['UNCL']) / tot:.0f} %)")
    out = {}
    for lab, sel in (("BIOCH (cell-free)", lambda aid: klass(names[aid]) == "BIOCH"), ("CELL", lambda aid: klass(names[aid]) == "CELL"),
                     ("THIOL subset of BIOCH (descriptive)", lambda aid: klass(names[aid]) == "BIOCH" and bool(THIOL.search(names[aid])))):
        rows = []
        for cid, grp in zip(g["cid"], g["group"]):
            use = {k: v for k, v in per[cid].items() if sel(k)}
            n = len(use)
            act = sum(v == "active" for v in use.values())
            rows.append(dict(cid=cid, group=grp, tested=n, frac=act / n if n else np.nan))
        out[lab] = analyse(pd.DataFrame(rows).dropna(subset=["frac"]), lab, a.min_tested if "THIOL" not in lab else 3, rng)
    mb, mc = out["BIOCH (cell-free)"], out["CELL"]
    print("\nREADING (as declared):")
    if mb is None:
        print("  INCONCLUSIVE: too few cell-free assays classified per compound.")
    elif mb[0]:
        print("  Q1 MET: the sulfones are frequent hitters in cell-free assays too (about as the thioether/background rate permits): the hit rate is not only a cell effect; consistent with thiol-reactive chemistry. " + (f"Partner in cell-free assays: {mb[1]}." ))
    elif mc is not None and mc[0]:
        print("  Q1 NOT MET, cell Q2 met: the high hit rate is specific to cell-based assays: cytotoxicity / reporter effects, not shown to be thiol chemistry; weight shifts to the artefact reading (issue 2).")
    else:
        print("  Neither met: no frequent-hitter behaviour after splitting (check coverage).")


if __name__ == "__main__":
    main()
