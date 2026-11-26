#!/usr/bin/env python
"""
E125 (declared in docs/experiment_log.md BEFORE it is run): does the sulfonylpyrimidine series' counter-screen pattern (KCNQ1 AID 2283, W236L patch clamp AID 2558, parental AID 2282) differ from other confirmed Kv7.2 hits, and which mechanism does it resemble? No internet; reads data/external/pubchem AID tables and reports/e91_series_members.csv.
Population: primary actives in AID 2239 that are ACTIVE in confirmation AID 2287 and NOT active in parental AID 2282. Series = e91 members in that set. Others = the rest. For each counter-screen, the share ACTIVE among compounds TESTED there; Fisher exact series vs others.
Mechanism expectations (stated, from Roche 2002 and the retigabine literature): NEM-like and retigabine-like both KCNQ1-inactive (no discrimination); W236L: retigabine-like -> lost (active share low), NEM-like (non-W236 site) -> retained. So only the 2558 column discriminates; KCNQ3 data are absent.
GATES: S1 series 2283-active share <= 0.25 AND lower than others with Fisher p < 0.05. S2 series 2558 tested >= 5 members AND series W236L-active share >= 0.60 (retained) [W236L-independent reading]; <= 0.20 -> W236-dependent reading; between -> UNRESOLVED.
Usage: python scripts\\e125_selectivity_pattern.py
"""
import pandas as pd
from scipy.stats import fisher_exact
from common import DIRS
from pubchem_kcnq2_fetch import per_cid, table


def main():
    R = DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    o = {a: per_cid(table(a, ext)) for a in (2239, 2287, 2282, 2283, 2558)}
    ser = set(pd.read_csv(R / "e91_series_members.csv")["cid"])
    pop = [c for c in o[2239].index if o[2239][c] == "active" and o[2287].get(c) == "active" and o[2282].get(c) != "active"]
    print(f"confirmed, parental-clean hits: {len(pop)}; series members among them: {len([c for c in pop if c in ser])}")
    res = {}
    for aid in (2283, 2558):
        row = {}
        for lab, sel in (("series", [c for c in pop if c in ser]), ("others", [c for c in pop if c not in ser])):
            t = [c for c in sel if c in o[aid].index]
            k = sum(o[aid][c] == "active" for c in t)
            row[lab] = (k, len(t))
        (ks, ns), (ko, no) = row["series"], row["others"]
        p = fisher_exact([[ks, ns - ks], [ko, no - ko]])[1] if ns and no else float("nan")
        print(f"AID {aid}: series active {ks}/{ns} ({ks / max(ns, 1):.2f}); others {ko}/{no} ({ko / max(no, 1):.2f}); Fisher p {p:.3g}")
        res[aid] = (ks, ns, ko, no, p)
    ks, ns, ko, no, p = res[2283]
    s1 = ns > 0 and ks / ns <= 0.25 and (no == 0 or ks / ns < ko / no) and p < 0.05
    print(f"S1 (KCNQ1-inactive beyond base rate): {'MET' if s1 else 'NOT MET'}")
    ks, ns, ko, no, p = res[2558]
    if ns < 5:
        r = f"UNRESOLVED (only {ns} series members tested in 2558; gate needs >= 5)"
    else:
        sh = ks / ns
        r = "W236L-INDEPENDENT (retained)" if sh >= 0.60 else "W236-DEPENDENT (lost)" if sh <= 0.20 else "UNRESOLVED (between 0.20 and 0.60)"
    print(f"S2 (W236L): series active {ks}/{ns}; reading: {r}")
    print("Reminder: the W236L patch-clamp assay tests the compounds that were active in earlier steps, so 'tested' is a selected subset; KCNQ3 not available.")


if __name__ == "__main__":
    main()
