#!/usr/bin/env python
"""
E153 (declared in docs/experiment_log.md BEFORE it is run): issue 9 / W236L question, second pass with a TIGHTER electrophile flag. E137 (14 coarse SMARTS) gave PARTLY: retained (W236L-independent) hits were 31 % flagged vs 10 % of lost, removing flagged compounds cut the gap from -0.091 to -0.033, but the E flag counted weak or non-electrophiles (Biginelli dihydropyrimidinones, enaminones, a dimedone adduct) that rank high, while strong electrophile types sat in the low tail. This script replaces the coarse enone rule by a strict one and re-asks the same questions on the same 449 compounds (reports/e134_family_table.csv: std, pct = C2 percentile, r58, family).
Origin (stated): the tightening was motivated by reading the E137 printout, so this is a refinement of a post hoc hypothesis, NOT an independent test; no fresh W236L-labelled data exist. SMARTS are generic chemistry (activated Michael acceptors without a beta donor atom, activated alkyl halides, acyl/sulfonyl halides, ring S-N acylated, thioacetate-type thioesters, etc.), fixed now, tested only for syntax and on toy molecules; no hit counts on the 449 were looked at; not to be edited after the run.
STRONG FLAG S (any of): michael [CX3H1,CX3H2;!a;!$(C-[#7,#8,#16])]=[CX3;!a]-[CX3]=O (unhindered beta carbon, no N/O/S donor: excludes enaminones, vinylogous carbamates/esters, Biginelli and dimedone adducts); cyano_acceptor [CX3;!a;!$(C-[#7,#8,#16])]=[CX3;!a]C#N; vinyl_sulfone [CX3;!a;!$(C-[#7,#8,#16])]=[CX3;!a][SX4](=O)=O; nitroalkene; maleimide O=C1C=CC(=O)N1; quinone; acyl_SN [SX2,sX2;R]~[#7;R]~[#6;R]=O (isothiazolinone type); thioester [#6][SX2][CX3](=O)[#6]; disulfide; halo_activated [CX4;$(C-[#6X3])][Cl,Br,I]; primary_BrI [CH2X4][Br,I]; epoxide_aziridine; isothiocyanate; aldehyde; acyl_sulfonyl_halide [CX3,SX4](=O)[F,Cl,Br]; snar_sulfone [#6]S(=O)(=O)c(:n):[n,s,o]; nitro_haloarene [F,Cl]c:c[N+](=O)[O-] or para; halo_azine [Cl,Br,F]c(:n):n.
Tests on all 449 (as E137, with S in place of E): S1 enrichment: S share RETAINED vs LOST, Fisher; ENRICHED if ratio >= 2 and p < 0.05. S2 low tail: S share among RETAINED with percentile < 0.40 vs other retained; met if share >= 0.60 and Fisher p < 0.05. S3 pooled gap without S-flagged compounds (cluster bootstrap, Butina 0.50, 2,000 resamples); met if >= -0.05. S4 (descriptive): gap retained-lost within S-flagged, and mean percentile of S-flagged LOST vs unflagged LOST (does the model under-rank strong electrophiles in general, or only the retained ones?).
Reading (fixed now): STRONG FLAG EXPLAINS if S2 and S3 met; PARTLY if S3 met but S2 not (carries the point estimate, not the tail) ; NOT ELECTROPHILE if gap without S <= -0.08; else UNRESOLVED. CANNOT BE RESOLVED if < 3 retained S-flagged, < 12 retained non-S or < 3 low-tail retained. Any reading is a hypothesis for the chemist dossier, not a model change.
Predictions: PARTLY 45 %; EXPLAINS 15 %; NOT ELECTROPHILE 15 %; UNRESOLVED 20 %; CANNOT 5 %. S1 ENRICHED ~60 %. Reason for the low EXPLAINS probability: by E137, 3 of the 7 low-tail retained compounds (thioether acetamide, pyrrolidinone ester, nitro-indole thioether) are not electrophiles by any rule here, so S2 needs 5 of 7.
Limits: 39 retained compounds; same data as the hypothesis origin; no reactivity calibration (E122); structural flags do not equal measured thiol reactivity (GSH assay is a CRO item).
Usage: python scripts\\e153_strong_electrophile_flag.py [--n-boot 2000]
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
    "michael": "[CX3H1,CX3H2;!a;!$(C-[#7,#8,#16])]=[CX3;!a]-[CX3]=O",
    "cyano_acceptor": "[CX3;!a;!$(C-[#7,#8,#16])]=[CX3;!a]C#N",
    "vinyl_sulfone": "[CX3;!a;!$(C-[#7,#8,#16])]=[CX3;!a][SX4](=O)=O",
    "nitroalkene": "[CX3;!a]=[CX3;!a][N+](=O)[O-]",
    "maleimide": "O=C1C=CC(=O)N1",
    "quinone": "[#6]1(=O)[#6]=,:[#6][#6](=O)[#6]=,:[#6]1",
    "acyl_SN": "[SX2,sX2;R]~[#7;R]~[#6;R]=O",
    "thioester": "[#6][SX2][CX3](=O)[#6]",
    "disulfide": "[SX2][SX2]",
    "halo_activated": "[CX4;$(C-[#6X3])][Cl,Br,I]",
    "primary_BrI": "[CH2X4][Br,I]",
    "epoxide_aziridine": "C1[O,N]C1",
    "isothiocyanate": "N=C=S",
    "aldehyde": "[CX3H1](=O)[#6]",
    "acyl_sulfonyl_halide": "[CX3,SX4](=O)[F,Cl,Br]",
    "snar_sulfone": "[#6]S(=O)(=O)c(:n):[n,s,o]",
    "nitro_haloarene_o": "[F,Cl]c:c[N+](=O)[O-]",
    "nitro_haloarene_p": "[F,Cl]c1ccc([N+](=O)[O-])cc1",
    "halo_azine": "[Cl,Br,F]c(:n):n",
}
PAT = {k: Chem.MolFromSmarts(v) for k, v in FLAGS.items()}
assert all(p is not None for p in PAT.values()), "SMARTS syntax error"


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


def boot_gap(pct, ret, mask, lab, n_boot):
    ucl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ucl}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(n_boot):
        idx = np.concatenate([mem[c] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        v = gap(pct, ret, idx[mask[idx]])
        if not np.isnan(v):
            bs.append(v)
    return np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)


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
    S = np.array([len(f) > 0 for f in fl])
    ret, pct = d["r58"].eq("active").to_numpy(), d["pct"].to_numpy(float)
    nr, nl = int(ret.sum()), int((~ret).sum())
    print(f"compounds {len(d)}: RETAINED {nr}, LOST {nl}; strong-electrophile-flagged {int(S.sum())}")
    print("flag counts (all / retained): " + ", ".join(f"{k} {sum(k in f for f in fl)}/{sum(k in f for f, r in zip(fl, ret) if r)}" for k in FLAGS if any(k in f for f in fl)))
    tab = [[int((S & ret).sum()), int((~S & ret).sum())], [int((S & ~ret).sum()), int((~S & ~ret).sum())]]
    p1 = fisher_exact(tab)[1]
    r_ret, r_lost = tab[0][0] / max(nr, 1), tab[1][0] / max(nl, 1)
    ratio = r_ret / r_lost if r_lost > 0 else float("inf")
    enriched = ratio >= 2 and p1 < 0.05
    print(f"\nS1 S share: RETAINED {tab[0][0]}/{nr} ({100 * r_ret:.0f} %), LOST {tab[1][0]}/{nl} ({100 * r_lost:.0f} %); ratio {ratio:.2f}; Fisher p {p1:.3g} -> {'ENRICHED' if enriched else 'not enriched'}")
    low, rest = ret & (pct < LOW), ret & (pct >= LOW)
    t2 = [[int((S & low).sum()), int((~S & low).sum())], [int((S & rest).sum()), int((~S & rest).sum())]]
    p2 = fisher_exact(t2)[1]
    share_low = t2[0][0] / max(low.sum(), 1)
    s2 = share_low >= 0.60 and p2 < 0.05
    print(f"S2 low-tail retained {int(low.sum())}; S share {t2[0][0]}/{int(low.sum())} ({100 * share_low:.0f} %) vs {t2[1][0]}/{int(rest.sum())} among the other retained; Fisher p {p2:.3g} -> {'met' if s2 else 'not met'}")
    print("\nRetained compounds (percentile, family, strong flags):")
    for i in np.where(ret)[0][np.argsort(pct[ret])]:
        print(f"   {pct[i]:.3f}  {d['family'][i]:11s} {','.join(fl[i]) or '-':22s} {d['std'][i]}")
    ns = ~S
    print(f"\nRETAINED S-flagged {int((S & ret).sum())}, non-S {int((ns & ret).sum())}, low-tail {int(low.sum())}")
    if (S & ret).sum() < 3 or (ns & ret).sum() < 12 or low.sum() < 3:
        print("READING: CANNOT BE RESOLVED")
        return
    lab, _ = butina(list(d["std"]), 0.5)
    g_all, g_ns = gap(pct, ret), gap(pct[ns], ret[ns])
    lo, hi = boot_gap(pct, ret, ns, lab, a.n_boot)
    g_s = gap(pct[S], ret[S]) if (S & ~ret).sum() >= 2 else float("nan")
    print(f"S3 pooled gap, all {g_all:+.3f}; WITHOUT strong electrophiles {g_ns:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'met' if g_ns >= -0.05 else 'not met'}")
    ml_s, ml_u = pct[S & ~ret].mean() if (S & ~ret).any() else float("nan"), pct[ns & ~ret].mean()
    print(f"S4 (descriptive) gap within S-flagged {g_s:+.3f}; mean percentile of LOST: S-flagged {ml_s:.3f} (n {int((S & ~ret).sum())}) vs unflagged {ml_u:.3f}")
    if g_ns >= -0.05 and s2:
        reading = "STRONG FLAG EXPLAINS"
    elif g_ns >= -0.05:
        reading = "PARTLY"
    elif g_ns <= -0.08:
        reading = "NOT ELECTROPHILE"
    else:
        reading = "UNRESOLVED"
    print(f"READING (as declared): {reading}")
    d.assign(S=S, flags=[",".join(f) for f in fl]).to_csv(R / "e153_flags.csv", index=False)
    (R / "e153_result.json").write_text(json.dumps(dict(reading=reading, enriched=enriched, p1=p1, ratio=ratio, share_low=share_low, p2=p2, gap_nonS=g_ns, lo=float(lo), hi=float(hi)), default=float))


if __name__ == "__main__":
    main()
