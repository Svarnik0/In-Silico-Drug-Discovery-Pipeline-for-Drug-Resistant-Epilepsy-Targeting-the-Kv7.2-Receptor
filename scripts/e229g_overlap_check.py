#!/usr/bin/env python
"""
E229g overlap check (descriptive; declared in docs/experiment_log.md BEFORE it is run): how much do the PREDICTED-ACTIVE sets of the three rankings (rank_best, rank_W, rank_C) overlap? Reads reports\\<package>_calls_PRIVATE.csv, _calls_rank_W_PRIVATE.csv, _calls_rank_C_PRIVATE.csv (made by e229c_precro_calls.py call --rank-col all). Changes no file except the optional list; no model, no gate.
Usage (project root): python scripts\\e229g_overlap_check.py [--package e229e]
Scoring of the declared prediction (E229g amendment A: the three PREDICTED-ACTIVE sets overlap by >= 50 % and none has more than 25 % unique members; 55 %), operationalised here BEFORE the run: (a) every pairwise Jaccard index >= 0.50; (b) for each set, the share of its members that are in neither other set <= 25 %. TRUE only if (a) and (b) both hold.
Also prints which compounds are PREDICTED-ACTIVE under one ranking only (blind ids), and whether the logP-window compounds among them differ.
"""
import argparse
import pandas as pd
from pathlib import Path
R = Path("reports")
ap = argparse.ArgumentParser(); ap.add_argument("--package", default="e229e", choices=["e229", "e229e"]); a = ap.parse_args()
pre = "e229c_calls" if a.package == "e229" else f"{a.package}_calls"
files = {"rank_best": R / f"{pre}_PRIVATE.csv", "rank_W": R / f"{pre}_rank_W_PRIVATE.csv", "rank_C": R / f"{pre}_rank_C_PRIVATE.csv"}
S = {}
for k, f in files.items():
    if not f.exists(): raise SystemExit(f"{f} not found: run  python scripts\\e229c_precro_calls.py call --package {a.package} --rank-col all")
    c = pd.read_csv(f, dtype={"blind_id": str}); S[k] = set(c.loc[c["call"] == "PREDICTED-ACTIVE", "blind_id"])
for k, v in S.items(): print(f"{k}: {len(v)} PREDICTED-ACTIVE")
ks = list(S); ok_a = True
for i in range(3):
    for j in range(i + 1, 3):
        A, B = S[ks[i]], S[ks[j]]; jac = len(A & B) / len(A | B) if A | B else float("nan")
        print(f"Jaccard {ks[i]} vs {ks[j]}: {jac:.2f} (shared {len(A & B)} of {len(A | B)})"); ok_a &= jac >= 0.5
ok_b = True
for k in ks:
    others = set().union(*[S[o] for o in ks if o != k]); uniq = S[k] - others; sh = len(uniq) / len(S[k]) if S[k] else 0
    print(f"{k}: unique members {len(uniq)} ({sh:.0%}) {sorted(uniq)}"); ok_b &= sh <= 0.25
print(f"in all three: {len(S['rank_best'] & S['rank_W'] & S['rank_C'])}; in any: {len(set().union(*S.values()))}")
print(f"(a) all pairwise Jaccard >= 0.50: {ok_a}; (b) unique share <= 25 % for every set: {ok_b}; DECLARED PREDICTION: {'TRUE' if ok_a and ok_b else 'FALSE'}")
