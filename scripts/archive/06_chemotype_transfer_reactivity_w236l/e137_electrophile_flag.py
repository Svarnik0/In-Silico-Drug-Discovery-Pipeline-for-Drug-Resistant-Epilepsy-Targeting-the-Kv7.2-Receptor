#!/usr/bin/env python
"""
E137 (declared in docs/experiment_log.md BEFORE it is run): E136 left the W236L gap in the OTHER family unexplained by coverage; by eye 7 of the 21 retained OTHER compounds that C2 ranks below the 40th percentile look like electrophiles or reactive sulfur compounds. Hypothesis X: electrophile status (thiol-reactive chemistry) separates the badly ranked retained hits, and the W236L gap is mostly an electrophile effect. The hypothesis comes from looking at those 21 structures (post hoc origin); the SMARTS list below is generic, fixed now, tested only for syntax on unrelated molecules, and is not to be edited after the run. Evaluation only; no training; uses reports/e134_family_table.csv (std, pct = C2 percentile, r58, family).
ELECTROPHILE FLAG E (any of): enone/acrylamide/arylidene-carbonyl [CX3;!a]=[CX3;!a][CX3]=O; acrylonitrile [CX3;!a]=[CX3;!a]C#N; vinyl sulfone [CX3;!a]=[CX3;!a][SX4](=O)=O; nitroalkene [CX3;!a]=[CX3;!a][N+](=O)[O-]; thioester [SX2][CX3]=O; disulfide [SX2][SX2]; S-N bond in a ring [#16;R]~[#7;R] with sulfur two-coordinate or oxidised ([SX2,sX2]); alkyl halide [CX4;!$(C(F)(F))][Cl,Br,I]; epoxide/aziridine C1[O,N]C1; isothiocyanate N=C=S; aldehyde [CX3H1](=O)[#6]; quinone [#6]1(=O)[#6]=,:[#6][#6](=O)[#6]=,:[#6]1; SNAr heteroaryl sulfone [#6]S(=O)(=O)c(:n):[n,s,o]; 2-halo azine [Cl,Br,F]c(:n):n.
DESCRIPTIVE (no gate): THIOCARBONYL [#6]=S share; counts per flag; the flag status of every RETAINED compound with its percentile.
Tests (all 449 compounds): T1 enrichment: Fisher exact of E status among RETAINED vs LOST (reported). T2 low tail: among RETAINED compounds, E share in the low tail (percentile < 0.40) vs the rest (Fisher exact). T3 gap without electrophiles: pooled gap (mean percentile RETAINED - LOST) over the compounds NOT flagged E, with a cluster bootstrap (Butina 0.50 over all compounds, 2,000 resamples); also the gap within E-flagged compounds (descriptive).
Reading (fixed now): ELECTROPHILE EXPLAINS if the pooled non-E gap >= -0.05 AND the E share of low-tail retained compounds >= 0.60 (T2) with Fisher p < 0.05; NOT ELECTROPHILE if the pooled non-E gap <= -0.08; PARTLY otherwise. Needs >= 12 RETAINED non-E compounds and >= 3 low-tail RETAINED compounds, else CANNOT BE RESOLVED.
Predictions: PARTLY ~45 %; ELECTROPHILE EXPLAINS ~25 %; NOT ELECTROPHILE ~25 %; CANNOT BE RESOLVED ~5 %. Limits: 39 retained compounds; E list is a coarse proxy for thiol reactivity (no reactivity calibration; E122 showed xtb descriptors do not calibrate); several flags (enones) are weak electrophiles; multiple families of chemistry inside E.
Usage: python scripts\\e137_electrophile_flag.py [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact

RDLogger.DisableLog("rdApp.*")
SEED = 2026
LOW = 0.40
FLAGS = {
    "enone": "[CX3;!a]=[CX3;!a][CX3]=O",
    "acrylonitrile": "[CX3;!a]=[CX3;!a]C#N",
    "vinyl_sulfone": "[CX3;!a]=[CX3;!a][SX4](=O)=O",
    "nitroalkene": "[CX3;!a]=[CX3;!a][N+](=O)[O-]",
    "thioester": "[SX2][CX3]=O",
    "disulfide": "[SX2][SX2]",
    "ring_S-N": "[SX2,sX2;R]~[#7;R]",
    "alkyl_halide": "[CX4;!$(C(F)(F))][Cl,Br,I]",
    "epoxide_aziridine": "C1[O,N]C1",
    "isothiocyanate": "N=C=S",
    "aldehyde": "[CX3H1](=O)[#6]",
    "quinone": "[#6]1(=O)[#6]=,:[#6][#6](=O)[#6]=,:[#6]1",
    "snar_sulfone": "[#6]S(=O)(=O)c(:n):[n,s,o]",
    "halo_azine": "[Cl,Br,F]c(:n):n",
}
PAT = {k: Chem.MolFromSmarts(v) for k, v in FLAGS.items()}
THIO = Chem.MolFromSmarts("[#6]=S")


def flags(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return []
    return [k for k, p in PAT.items() if m.HasSubstructMatch(p)]


def gap(pct, ret, idx=None):
    if idx is not None:
        pct, ret = pct[idx], ret[idx]
    if ret.sum() < 2 or (~ret).sum() < 2:
        return np.nan
    return float(pct[ret].mean() - pct[~ret].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    from common import DIRS, ensure_directories
    from company_eval import butina
    ensure_directories()
    R = DIRS["reports"]
    d = pd.read_csv(R / "e134_family_table.csv").reset_index(drop=True)
    fl = [flags(s) for s in d["std"]]
    E = np.array([len(f) > 0 for f in fl])
    thio = np.array([bool(Chem.MolFromSmiles(s).HasSubstructMatch(THIO)) if Chem.MolFromSmiles(s) is not None else False for s in d["std"]])
    ret, pct = d["r58"].eq("active").to_numpy(), d["pct"].to_numpy(float)
    print(f"compounds {len(d)}: RETAINED {int(ret.sum())}, LOST {int((~ret).sum())}; electrophile-flagged {int(E.sum())}")
    print("flag counts (all / retained): " + ", ".join(f"{k} {sum(k in f for f in fl)}/{sum(k in f for f, r in zip(fl, ret) if r)}" for k in FLAGS if any(k in f for f in fl)))
    print(f"THIOCARBONYL (descriptive): retained {int((thio & ret).sum())} of {int(ret.sum())}, lost {int((thio & ~ret).sum())} of {int((~ret).sum())}")
    tab = [[int((E & ret).sum()), int((~E & ret).sum())], [int((E & ~ret).sum()), int((~E & ~ret).sum())]]
    p1 = fisher_exact(tab)[1]
    print(f"\nT1 E share: RETAINED {tab[0][0]}/{int(ret.sum())} ({100 * tab[0][0] / ret.sum():.0f} %), LOST {tab[1][0]}/{int((~ret).sum())} ({100 * tab[1][0] / (~ret).sum():.0f} %); Fisher p {p1:.3g}")
    low = ret & (pct < LOW)
    rest = ret & (pct >= LOW)
    t2 = [[int((E & low).sum()), int((~E & low).sum())], [int((E & rest).sum()), int((~E & rest).sum())]]
    p2 = fisher_exact(t2)[1]
    share_low = t2[0][0] / max(low.sum(), 1)
    print(f"T2 retained in the low tail (percentile < {LOW}): {int(low.sum())}; E share {t2[0][0]}/{int(low.sum())} ({100 * share_low:.0f} %) vs {t2[1][0]}/{int(rest.sum())} ({100 * t2[1][0] / max(rest.sum(), 1):.0f} %) among the other retained; Fisher p {p2:.3g}")
    print("\nRetained compounds (percentile, family, flags):")
    for i in np.where(ret)[0][np.argsort(pct[ret])]:
        print(f"   {pct[i]:.3f}  {d['family'][i]:11s} {','.join(fl[i]) or '-':22s} {d['std'][i]}")
    ne = ~E
    print(f"\nRETAINED non-E {int((ne & ret).sum())}, low-tail retained {int(low.sum())}")
    if (ne & ret).sum() < 12 or low.sum() < 3:
        print("READING: CANNOT BE RESOLVED")
        return
    g_ne = gap(pct[ne], ret[ne])
    g_e = gap(pct[E], ret[E]) if (E & ret).sum() >= 2 and (E & ~ret).sum() >= 2 else float("nan")
    lab, _ = butina(list(d["std"]), 0.5)
    ucl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ucl}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(a.n_boot):
        idx = np.concatenate([mem[c] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        v = gap(pct, ret, idx[ne[idx]])
        if not np.isnan(v):
            bs.append(v)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"T3 pooled gap, all {gap(pct, ret):+.3f}; WITHOUT electrophiles {g_ne:+.3f} [{lo:+.3f}, {hi:+.3f}]; within E-flagged {g_e:+.3f} (descriptive)")
    reading = "ELECTROPHILE EXPLAINS" if (g_ne >= -0.05 and share_low >= 0.60 and p2 < 0.05) else "NOT ELECTROPHILE" if g_ne <= -0.08 else "PARTLY"
    print(f"READING (as declared): {reading}")
    d.assign(E=E, flags=[",".join(f) for f in fl]).to_csv(R / "e137_flags.csv", index=False)
    (R / "e137_result.json").write_text(json.dumps(dict(reading=reading, gap_nonE=g_ne, lo=float(lo), hi=float(hi), share_low=share_low, p2=p2), default=float))


if __name__ == "__main__":
    main()
