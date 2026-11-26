#!/usr/bin/env python
"""
E134 (declared in docs/experiment_log.md BEFORE it is run): is the W236L gap (issue 9, E128c pooled -0.091 [-0.183, -0.011]) carried by one chemotype family or spread over several, and does BAG8 rank a retigabine-like family low in general (issue 4, retigabine-site blindness)? Evaluation only; no model is trained; uses reports/e128c_scores.csv (449 compounds with their within-stratum percentile 'pct' of C2, the frozen HTS recipe scored as in E128c, W236L status 'r58', standardised SMILES 'std').
Families (generic SMARTS, first match wins, fixed now): RET_LIKE = anilide NH-C(=O)-C with a benzylic CH2-N elsewhere ([NX3H]([CX3](=O)[#6])c and c[CH2][NX3]); ANILIDE = c[NX3H][CX3](=O)[#6]; UREA_CARB = [NX3][CX3](=O)[NX3,OX2]; SULFONAMIDE = [#6][SX4](=O)(=O)[NX3]; ACID = [CX3](=O)[OX2H1,OX1-]; BASIC_AMINE = aliphatic amine not attached to C=O/aryl/S; OTHER = the rest. RET_LIKE is a rough proxy for the retigabine pharmacophore, not a validated one.
Q1 (gap by family): a family QUALIFIES with >= 5 RETAINED and >= 15 LOST compounds. For each qualifying family: within-family gap (mean percentile RETAINED - LOST) and the pooled gap with that family left out (leave-one-family-out, LOFO), each with a cluster bootstrap (Butina 0.50, 2,000 resamples) 95 % interval. Reading: CONCENTRATED if some qualifying family has a within-family gap <= -0.10 AND a LOFO pooled gap >= -0.05; SPREAD if at least 2 qualifying families have a within-family gap <= -0.05 and none meets CONCENTRATED; CANNOT BE RESOLVED if fewer than 2 families qualify; otherwise UNRESOLVED.
Q2 (issue 4, descriptive gate): RET_LIKE LOW if RET_LIKE has >= 20 compounds and their mean percentile is <= the all-compound mean - 0.10; NOT LOW if >= 20 compounds and it is not; CANNOT BE RESOLVED below 20. (All compounds here are confirmed KCNQ2 actives, so a low mean percentile means C2 ranks that chemistry near the inactive reference.)
Predictions: Q1 UNRESOLVED ~50 %, SPREAD ~25 %, CONCENTRATED ~15 %, CANNOT BE RESOLVED ~10 %; Q2 NOT LOW ~55 %, RET_LIKE LOW ~20 %, CANNOT BE RESOLVED ~25 %.
Usage: python scripts\\e134_family_stratification.py [--n-boot 2000] [--input reports\\e128c_scores.csv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
SEED = 2026
FAMILIES = [
    ("RET_LIKE", ["[NX3H]([CX3](=O)[#6])c", "c[CH2][NX3]"]),
    ("ANILIDE", ["c[NX3H][CX3](=O)[#6]"]),
    ("UREA_CARB", ["[NX3][CX3](=O)[NX3,OX2]"]),
    ("SULFONAMIDE", ["[#6][SX4](=O)(=O)[NX3]"]),
    ("ACID", ["[CX3](=O)[OX2H1,OX1-]"]),
    ("BASIC_AMINE", ["[NX3;!$(N-C=[O,S,N]);!$(N-a);!$(N-S);!$(N=*);!$(N#*)]"]),
]
PAT = [(n, [Chem.MolFromSmarts(s) for s in sm]) for n, sm in FAMILIES]
MIN_RET, MIN_LOST = 5, 15


def family(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return "OTHER"
    for name, pats in PAT:
        if all(m.HasSubstructMatch(p) for p in pats):
            return name
    return "OTHER"


def gap(pct, ret, idx=None):
    if idx is not None:
        pct, ret = pct[idx], ret[idx]
    if ret.sum() < 2 or (~ret).sum() < 2:
        return np.nan
    return float(pct[ret].mean() - pct[~ret].mean())


def boot_ci(fn, lab, n, rng):
    ucl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ucl}
    out = []
    for _ in range(n):
        idx = np.concatenate([mem[c] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        v = fn(idx)
        if not np.isnan(v):
            out.append(v)
    return tuple(np.percentile(out, [2.5, 97.5])) if len(out) >= 100 else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--input", default=None)
    a = ap.parse_args()
    from common import DIRS, ensure_directories
    from company_eval import butina
    ensure_directories()
    R = DIRS["reports"]
    d = pd.read_csv(Path(a.input) if a.input else R / "e128c_scores.csv").reset_index(drop=True)
    d["family"] = [family(s) for s in d["std"]]
    ret, pct = d["r58"].eq("active").to_numpy(), d["pct"].to_numpy(float)
    fam = d["family"].to_numpy()
    lab, _ = butina(list(d["std"]), 0.5)
    rng = np.random.default_rng(SEED)
    g_all = gap(pct, ret)
    print(f"compounds {len(d)} (RETAINED {int(ret.sum())}, LOST {int((~ret).sum())}); pooled gap {g_all:+.3f}; overall mean percentile {pct.mean():.3f}")
    print(f"\n{'family':12s} {'n':>4s} {'ret':>4s} {'lost':>5s} {'mean pct ret':>13s} {'mean pct lost':>14s} {'all':>6s}  qualifies")
    qual = []
    for f in [x[0] for x in FAMILIES] + ["OTHER"]:
        m = fam == f
        nr, nl = int((m & ret).sum()), int((m & ~ret).sum())
        q = nr >= MIN_RET and nl >= MIN_LOST
        if q:
            qual.append(f)
        mr = f"{pct[m & ret].mean():.3f}" if nr else "  -  "
        ml = f"{pct[m & ~ret].mean():.3f}" if nl else "  -  "
        ma = f"{pct[m].mean():.3f}" if m.sum() else "  -  "
        print(f"{f:12s} {int(m.sum()):4d} {nr:4d} {nl:5d} {mr:>13s} {ml:>14s} {ma:>6s}  {'YES' if q else 'no'}")
    print()
    within, lofo = {}, {}
    for f in qual:
        m = fam == f
        w = gap(pct[m], ret[m])
        wl = boot_ci(lambda idx: gap(pct, ret, idx[fam[idx] == f]), lab, a.n_boot, rng)
        keep = ~m
        lo_ = gap(pct[keep], ret[keep])
        ll = boot_ci(lambda idx: gap(pct, ret, idx[fam[idx] != f]), lab, a.n_boot, rng)
        within[f], lofo[f] = w, lo_
        print(f"  {f:12s} within-family gap {w:+.3f} [{wl[0]:+.3f}, {wl[1]:+.3f}];  pooled gap without it {lo_:+.3f} [{ll[0]:+.3f}, {ll[1]:+.3f}]")
    if len(qual) < 2:
        q1 = "CANNOT BE RESOLVED"
    elif any(within[f] <= -0.10 and lofo[f] >= -0.05 for f in qual):
        q1 = "CONCENTRATED"
    elif sum(within[f] <= -0.05 for f in qual) >= 2:
        q1 = "SPREAD"
    else:
        q1 = "UNRESOLVED"
    print(f"\nQ1 READING (as declared): {q1}   (qualifying families: {qual})")
    m = fam == "RET_LIKE"
    if m.sum() < 20:
        q2 = "CANNOT BE RESOLVED"
    else:
        q2 = "RET_LIKE LOW" if pct[m].mean() <= pct.mean() - 0.10 else "NOT LOW"
    print(f"Q2 READING (as declared): {q2}   (RET_LIKE n {int(m.sum())}" + (f", mean percentile {pct[m].mean():.3f} vs all {pct.mean():.3f})" if m.sum() else ")"))
    d.to_csv(R / "e134_family_table.csv", index=False)
    (R / "e134_result.json").write_text(json.dumps(dict(q1=q1, q2=q2, qualifying=qual, within=within, lofo=lofo), default=float))


if __name__ == "__main__":
    main()
