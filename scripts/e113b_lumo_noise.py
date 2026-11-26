#!/usr/bin/env python
"""
E113b: two checks on E113 (declared in docs/experiment_log.md BEFORE this script is run). No lab, no model training.
Input: reports\\e113_snar_descriptors.csv (written by E113; columns can, active, tda, dE, lumo). Same GFN2-xTB set-up as E113 (e113_snar_desc.py).
PART 1 LUMO localisation (all unique sulfones): Mulliken population of the LUMO of the methyl-truncated sulfone, summed over (a) the pyrimidine ring atoms, (b) the sulfonyl group (S, two O, methyl C), (c) the rest (amide partner and 5-substituent); also the population on the ring carbon C2 that carries the sulfonyl.
PART 2 conformer noise of dE_sub: 12 compounds (6 TDA + 6 non-TDA, chosen with seed 113), dE_sub recomputed with 4 different conformer-embedding seeds (7, 11, 13, 17; 3 conformers each); SD across seeds per compound.
READINGS (fixed now): P1 'LUMO sits on the amide partner, not the warhead ring': among TDA compounds the median fraction on the pyrimidine ring < 0.30 and on (c) >= 0.50. P1' 'LUMO on the warhead ring': median pyrimidine-ring fraction >= 0.50. Otherwise 'mixed'. N1 noise: if the median across-seed SD of dE_sub >= 0.10 eV, the E113 reading R2 is DOWNGRADED to 'inconclusive (descriptor too noisy)'; if the median SD < 0.10 eV, R2 stands. The TDA vs non-TDA median difference seen in E113 was 0.009 eV; report it against the median SD. No gate; nothing adopted.
Usage: python scripts\\e113b_lumo_noise.py [--quick]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
sys.path.insert(0, str(Path(__file__).parent))
import e113_snar_desc as D
from tblite.interface import Calculator
SULF = Chem.MolFromSmarts("[#6][SX4](=O)(=O)c(n)n")
def lumo_fractions(sulf_smi, seed=7):
    e, at = D.opt(sulf_smi, nconf=3, seed=seed)
    c = Calculator("GFN2-xTB", at.get_atomic_numbers(), at.get_positions() / 0.529177210903); c.set("verbosity", 0); c.set("save-integrals", 1)
    r = c.singlepoint()
    S, C = np.array(r["overlap-matrix"]), np.array(r["orbital-coefficients"]); occ, en = np.array(r["orbital-occupations"]), np.array(r["orbital-energies"])
    om = np.array(c.get("shell-map"))[np.array(c.get("orbital-map"))]; lu = int(np.where(occ < 1e-3)[0][np.argmin(en[occ < 1e-3])])
    v = C[:, lu]; pop_ao = v * (S @ v); n = len(at); pop = np.zeros(n)
    for mu, a in enumerate(om): pop[a] += pop_ao[mu]
    m = Chem.MolFromSmiles(sulf_smi); h = m.GetSubstructMatch(SULF); cme, s, o1, o2, c2 = h[0], h[1], h[2], h[3], h[4]
    ring = [x for x in m.GetRingInfo().AtomRings() if c2 in x][0]
    ringset, sul = set(ring), {cme, s, o1, o2}
    fr = lambda idx: float(sum(pop[i] for i in idx) / pop.sum())
    rest = [i for i in range(n) if i not in ringset and i not in sul]
    return dict(f_ring=fr(ringset), f_sulfonyl=fr(sul), f_rest=fr(rest), f_c2=fr([c2]))
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    g = pd.read_csv("reports/e113_snar_descriptors.csv")
    if a.quick: g = pd.concat([g[g["tda"]].head(2), g[~g["tda"]].head(2)])
    rows = []
    for _, r in g.iterrows():
        sulf, _ = D.truncate_and_thioether(r["can"]); f = lumo_fractions(sulf); f.update(can=r["can"], tda=bool(r["tda"]), active=bool(r["active"])); rows.append(f); print(f"{'TDA' if r['tda'] else 'oth'} ring {f['f_ring']:.2f} sulfonyl {f['f_sulfonyl']:.2f} rest {f['f_rest']:.2f} C2 {f['f_c2']:.2f}", flush=True)
    L = pd.DataFrame(rows); L.to_csv("reports/e113b_lumo_fractions.csv", index=False)
    for nm, m in (("TDA", L["tda"]), ("non-TDA", ~L["tda"])):
        if m.any(): print(f"PART 1 {nm} (n {int(m.sum())}): median fraction ring {L.loc[m,'f_ring'].median():.2f}, sulfonyl {L.loc[m,'f_sulfonyl'].median():.2f}, rest {L.loc[m,'f_rest'].median():.2f}, C2 {L.loc[m,'f_c2'].median():.3f}")
    t = L[L["tda"]]; rg, rs = t["f_ring"].median(), t["f_rest"].median()
    print("PART 1 READING:", "P1 LUMO sits on the amide partner, not the warhead ring" if rg < 0.30 and rs >= 0.50 else "P1' LUMO on the warhead ring" if rg >= 0.50 else "mixed")
    rng = np.random.default_rng(113); k = 2 if a.quick else 6
    pick = list(rng.choice(g[g["tda"]]["can"].to_numpy(), min(k, int(g["tda"].sum())), replace=False)) + list(rng.choice(g[~g["tda"]]["can"].to_numpy(), min(k, int((~g["tda"]).sum())), replace=False))
    sds = []
    for smi in pick:
        sulf, thio = D.truncate_and_thioether(smi); v = []
        for sd in (7, 11, 13, 17):
            A, B = D.opt(sulf, nconf=3, seed=sd), D.opt(thio, nconf=3, seed=sd); v.append(B[0] - A[0])
        sds.append(float(np.std(v, ddof=1))); print(f"noise: dE_sub over 4 seeds mean {np.mean(v):+.3f} SD {sds[-1]:.3f} eV", flush=True)
    med = float(np.median(sds)); print(f"PART 2 median across-seed SD {med:.3f} eV (max {max(sds):.3f}); E113 TDA vs non-TDA median difference was 0.009 eV")
    print("PART 2 READING:", "N1 noise >= 0.10 eV: E113 R2 DOWNGRADED to inconclusive (descriptor too noisy)" if med >= 0.10 else "N1 noise < 0.10 eV: E113 R2 stands")
if __name__ == "__main__": main()
