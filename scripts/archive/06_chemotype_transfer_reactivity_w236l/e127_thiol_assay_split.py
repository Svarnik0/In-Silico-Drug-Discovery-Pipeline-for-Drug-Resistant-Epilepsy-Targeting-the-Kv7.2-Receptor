#!/usr/bin/env python
"""
E127 (declared in docs/experiment_log.md BEFORE it is run): in the two thiol/selenol-enzyme assays that flagged the sulfones in E123 (AID 485364 peroxiredoxin, AID 588453 TrxR1), is the activity specific to the Kv7.2-active thiadiazole-amide members (TDA) or shared by the other-amide members (OTH)? No internet; reads reports/e117_assaysummary_cache.json, reports/e117_promiscuity.csv, AID 2239 table.
Per AID: active share among tested TDA vs OTH sulfones, Fisher exact.
Reading per AID: SHARED if both shares >= 0.80; TDA-ENRICHED if TDA share - OTH share >= 0.25 and Fisher p < 0.05; OTH-ENRICHED if the reverse; otherwise MIXED. Needs >= 8 tested in each group, else TOO FEW.
Part 2 (descriptive, no gate): within the series, Kv7.2 primary outcome (AID 2239) versus the number of the two assays in which the compound was active (0, 1, 2), Fisher on (both active vs not) x (Kv7.2 active vs not).
Predictions (written knowing the E123 counts, which already bound the answer: >= 34 of <= 36 tested OTH members must be active in 485364): SHARED in both AIDs ~85%; Part 2 shows no association (p > 0.05) ~80%.
Usage: python scripts\\e127_thiol_assay_split.py
"""
import json
import pandas as pd
from scipy.stats import fisher_exact
from common import DIRS, ensure_directories
from pubchem_kcnq2_fetch import per_cid, table

AIDS = (485364, 588453)


def main():
    ensure_directories()
    R = DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    cache = json.loads((R / "e117_assaysummary_cache.json").read_text())
    g = pd.read_csv(R / "e117_promiscuity.csv")[["cid", "group"]]
    g = g[g["group"].isin(["SUL_TDA", "SUL_OTH"])]
    o2239 = per_cid(table(2239, ext))
    rows = []
    for cid, grp in zip(g["cid"], g["group"]):
        d = {}
        for aid, o, nm in cache.get(str(cid), []) or []:
            if aid in AIDS and o in ("active", "inactive"):
                d[aid] = "active" if (o == "active" or d.get(aid) == "active") else "inactive"
        rows.append(dict(cid=cid, group=grp, kv72=o2239.get(int(cid), "na"), **{str(a): d.get(a, "untested") for a in AIDS}))
    t = pd.DataFrame(rows)
    t.to_csv(R / "e127_table.csv", index=False)
    for aid in AIDS:
        x = t[t[str(aid)] != "untested"]
        res = {}
        for gname in ("SUL_TDA", "SUL_OTH"):
            y = x[x["group"] == gname]
            res[gname] = (int((y[str(aid)] == "active").sum()), len(y))
        (ka, na), (ko, no) = res["SUL_TDA"], res["SUL_OTH"]
        print(f"AID {aid}: TDA active {ka}/{na}; OTH active {ko}/{no}", end="")
        if na < 8 or no < 8:
            print("  -> TOO FEW")
            continue
        p = fisher_exact([[ka, na - ka], [ko, no - ko]])[1]
        sa, so = ka / na, ko / no
        r = "SHARED" if (sa >= 0.80 and so >= 0.80) else "TDA-ENRICHED" if (sa - so >= 0.25 and p < 0.05) else "OTH-ENRICHED" if (so - sa >= 0.25 and p < 0.05) else "MIXED"
        print(f"; Fisher p {p:.3g} -> {r}")
    both = t[(t[str(AIDS[0])] != "untested") & (t[str(AIDS[1])] != "untested")]
    if len(both) >= 20:
        b = (both[str(AIDS[0])] == "active") & (both[str(AIDS[1])] == "active")
        k = both["kv72"] == "active"
        tab = [[int((b & k).sum()), int((b & ~k).sum())], [int((~b & k).sum()), int((~b & ~k).sum())]]
        print(f"\nPart 2 (descriptive): series members tested in both assays {len(both)}; [active in both & Kv7.2 active, both & inactive; not both & Kv7.2 active, not both & inactive] = {tab}; Fisher p {fisher_exact(tab)[1]:.3g}")
    else:
        print("\nPart 2: fewer than 20 members tested in both assays; not evaluated")


if __name__ == "__main__":
    main()
