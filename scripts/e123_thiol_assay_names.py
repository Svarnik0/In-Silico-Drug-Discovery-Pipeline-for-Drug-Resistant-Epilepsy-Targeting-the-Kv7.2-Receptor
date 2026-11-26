#!/usr/bin/env python
"""
E123 (declared in docs/experiment_log.md BEFORE it is run): did any PubChem assay that is explicitly about thiol reactivity / redox / covalent behaviour test the sulfonylpyrimidine sulfones? No internet; reads reports/e117_assaysummary_cache.json and reports/e117_promiscuity.csv (cid, group).
PROFILING regex on the assay NAME (fixed now): thiol|sulfhydryl|glutathione|\\bGSH\\b|ALARM|MSTI|reactiv|electrophil|covalent|maleimide|redox|cysteine-reactive|thioredoxin|nucleophil
Per matching AID: sulfones (SUL_TDA + SUL_OTH) tested n_s, active k_s; controls (THIO + BG) tested n_c, active k_c.
GATE T1 (any AID with n_s >= 20, sulfone active share >= 0.30, control active share <= 0.10, Fisher p < 0.05). If no profiling AID has n_s >= 20, the reading is NO PROFILING DATA (not a negative).
Usage: python scripts\\e123_thiol_assay_names.py
"""
import json, re
import pandas as pd
from scipy.stats import fisher_exact
from common import DIRS

PROF = re.compile(r"thiol|sulfhydryl|glutathione|\bGSH\b|ALARM|MSTI|reactiv|electrophil|covalent|maleimide|redox|cysteine-reactive|thioredoxin|nucleophil", re.I)
EXCL = {2239, 2287, 2282, 2283, 2558}


def main():
    R = DIRS["reports"]
    cache = json.loads((R / "e117_assaysummary_cache.json").read_text())
    g = pd.read_csv(R / "e117_promiscuity.csv")[["cid", "group"]]
    rows = []
    for cid, grp in zip(g["cid"], g["group"]):
        best = {}
        for aid, o, nm in cache.get(str(cid), []) or []:
            if aid in EXCL or o not in ("active", "inactive") or not PROF.search(nm or ""):
                continue
            best[aid] = (("active" if (o == "active" or best.get(aid, ("", ""))[0] == "active") else "inactive"), nm)
        for aid, (o, nm) in best.items():
            rows.append(dict(cid=cid, group=grp, aid=aid, active=o == "active", name=nm))
    d = pd.DataFrame(rows)
    allnames = {aid: nm for c in cache.values() for aid, _, nm in (c or [])}
    print(f"profiling-named AIDs in the cache (any compound): {sum(bool(PROF.search(n or '')) for n in allnames.values())} of {len(allnames)} distinct AIDs")
    if d.empty:
        print("READING: NO PROFILING DATA - none of the cached compounds was tested in an assay whose name matches the profiling terms (this is absence of data, not a negative).")
        return
    out, hit = [], False
    for aid, x in d.groupby("aid"):
        s, c = x[x["group"].isin(["SUL_TDA", "SUL_OTH"])], x[x["group"].isin(["THIO", "BG"])]
        ns, ks, nc, kc = len(s), int(s["active"].sum()), len(c), int(c["active"].sum())
        p = fisher_exact([[ks, ns - ks], [kc, nc - kc]])[1] if ns and nc else float("nan")
        ok = ns >= 20 and ks / ns >= 0.30 and (nc == 0 or kc / nc <= 0.10) and p < 0.05
        hit |= ok
        out.append(dict(aid=aid, name=x["name"].iloc[0][:90], n_sulfone=ns, act_sulfone=ks, n_ctrl=nc, act_ctrl=kc, p=p, T1=ok))
    t = pd.DataFrame(out).sort_values("n_sulfone", ascending=False)
    t.to_csv(R / "e123_thiol_assays.csv", index=False)
    print(t.to_string(index=False))
    big = (t["n_sulfone"] >= 20).any()
    print("\nREADING: " + ("T1 MET - a thiol/redox/covalent-named assay flags the sulfones" if hit else "T1 NOT MET - profiling assays exist and the sulfones do not stand out" if big else "NO PROFILING DATA at n >= 20 sulfones (absence of data, not a negative)"))


if __name__ == "__main__":
    main()
