#!/usr/bin/env python
"""
E113c: noise-cancelled re-run of E113 plus a direct test of the E113b 'hint' (the thiadiazole amide makes the pyrimidine ring more electron-poor). Declared in docs/experiment_log.md BEFORE the real run. No lab, no model training.
Input: reports\\e113_snar_descriptors.csv (columns can, active, tda). Needs tblite and ase; scripts\\e113_snar_desc.py next to this file.
Protocol (per unique methyl-truncated sulfone, two independent embedding seeds A=7 and B=11): 12 ETKDG conformers of the sulfone, each optimised with GFN2-xTB; the lowest-energy conformer is kept. The thioether energy is the LOWEST of (i) the thioether relaxed from the optimised sulfone geometry (sulfonyl oxygens deleted) and (ii) 12 own ETKDG conformers (conformer noise and rotamer mismatch both reduced; protocol changed after a ladder-only check, see declaration). Descriptors: dE_sub = E(thioether) - E(sulfone) (LOWER = easier substitution), LUMO energy (eV) of the sulfone, Mulliken charge on the ring carbon C2, condensed Fukui f+(C2) = q(neutral) - q(anion at the same geometry). Test-retest SD per compound = |A - B| / sqrt(2); the reported value is the mean of A and B.
Reference ladder (same protocol): 5-NO2, CF3, COOMe, Cl, H, Me, OMe, NH2 2-(methylsulfonyl)pyrimidines; validity requires dE_sub NO2 < Cl < H < NH2 and LUMO NO2 < Cl < H < NH2.
READINGS (fixed now): N2 noise criterion: median test-retest SD of dE_sub < 0.05 eV; if not met, every dE_sub reading is 'inconclusive (descriptor too noisy)'. C1 'the series ring is intrinsically more reactive': N2 met AND median dE_sub (TDA) - median (non-TDA) <= -0.10 eV AND Mann-Whitney one-sided p < 0.05 AND AUC(-dE_sub, active vs inactive) >= 0.80 with bootstrap lower bound > 0.65. C2 'not more reactive': N2 met AND median difference > -0.05 eV AND (AUC <= 0.65 or its interval includes 0.5). Otherwise inconclusive. H1 (the hint): median LUMO energy (TDA) - (non-TDA) <= -0.30 eV AND the difference >= 3 x median test-retest SD of the LUMO energy. Descriptive only: C2 charge, f+(C2), AUC of the TDA indicator itself (ceiling for any descriptor that is collinear with TDA), rank of the 2 non-TDA actives by dE_sub among the 40 non-TDA. Neither reading proves or excludes covalent action.
Usage: python scripts\\e113c_snar_robust.py [--workers 6] [--ladder-only] [--quick]    (set OMP_NUM_THREADS=1 is done inside)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from ase import Atoms
from ase.optimize import LBFGS
from tblite.ase import TBLite
from tblite.interface import Calculator
sys.path.insert(0, str(Path(__file__).parent))
import e113_snar_desc as D
EV, BOHR = 27.211386, 0.529177210903
SULF = Chem.MolFromSmarts("[#6][SX4](=O)(=O)c(n)n")
LADDER = [("5-NO2", "CS(=O)(=O)c1ncc([N+](=O)[O-])cn1"), ("5-CF3", "CS(=O)(=O)c1ncc(C(F)(F)F)cn1"), ("5-COOMe", "CS(=O)(=O)c1ncc(C(=O)OC)cn1"), ("5-Cl", "CS(=O)(=O)c1ncc(Cl)cn1"), ("5-H", "CS(=O)(=O)c1ncccn1"), ("5-Me", "CS(=O)(=O)c1ncc(C)cn1"), ("5-OMe", "CS(=O)(=O)c1ncc(OC)cn1"), ("5-NH2", "CS(=O)(=O)c1ncc(N)cn1")]
def relax(at):
    at.calc = TBLite(method="GFN2-xTB", verbosity=0); LBFGS(at, logfile=None).run(fmax=0.05, steps=400); return float(at.get_potential_energy())
def one(job):
    smi, seed, nconf = job
    m0 = Chem.MolFromSmiles(smi); h = m0.GetSubstructMatch(SULF); o1, o2, c2 = h[2], h[3], h[4]
    m = Chem.AddHs(m0); cids = list(AllChem.EmbedMultipleConfs(m, numConfs=nconf, randomSeed=seed)); z = [a.GetAtomicNum() for a in m.GetAtoms()]; best = None
    for cid in cids:
        at = Atoms(numbers=z, positions=m.GetConformer(cid).GetPositions())
        try: e = relax(at)
        except Exception: continue
        if best is None or e < best[0]: best = (e, at.copy())
    if best is None: return None
    es, at = best
    keep = [i for i in range(len(at)) if i not in (o1, o2)]; thio = Atoms(numbers=at.get_atomic_numbers()[keep], positions=at.get_positions()[keep])
    et = relax(thio)                      # candidate 1: thioether relaxed from the sulfone geometry
    tsmi = Chem.MolFromSmiles(smi); tw = Chem.RWMol(tsmi)
    for i in sorted((o1, o2), reverse=True): tw.RemoveAtom(i)
    tm = tw.GetMol(); Chem.SanitizeMol(tm); tm = Chem.AddHs(tm); tcids = list(AllChem.EmbedMultipleConfs(tm, numConfs=nconf, randomSeed=seed)); tz = [x.GetAtomicNum() for x in tm.GetAtoms()]
    for cid in tcids:                     # candidates 2..: own conformer search of the thioether; keep the lowest of all candidates
        tat = Atoms(numbers=tz, positions=tm.GetConformer(cid).GetPositions())
        try: e2 = relax(tat)
        except Exception: continue
        et = min(et, e2)
    pos = at.get_positions() / BOHR; zz = at.get_atomic_numbers()
    c = Calculator("GFN2-xTB", zz, pos); c.set("verbosity", 0); r = c.singlepoint()
    en, occ, q0 = np.array(r["orbital-energies"]) * EV, np.array(r["orbital-occupations"]), np.array(r["charges"])
    ca = Calculator("GFN2-xTB", zz, pos, charge=-1.0, uhf=1); ca.set("verbosity", 0); qa = np.array(ca.singlepoint()["charges"])
    return dict(can=smi, seed=seed, dE=et - es, lumo=float(en[occ < 1e-3].min()), q_c2=float(q0[c2]), fplus_c2=float(q0[c2] - qa[c2]))
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--quick", action="store_true"); ap.add_argument("--ladder-only", action="store_true"); ap.add_argument("--reuse", action="store_true"); ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args(); rng = np.random.default_rng(113)
    g = pd.read_csv("reports/e113_snar_descriptors.csv")
    if a.quick: g = pd.concat([g[g["tda"]].head(2), g[~g["tda"]].head(2)])
    g["trunc"] = [D.truncate_and_thioether(s)[0] for s in g["can"]]
    uniq = sorted({s for _, s in LADDER} if a.ladder_only else set(g["trunc"]) | {s for _, s in LADDER}); print(f"{len(g)} sulfones -> {len(uniq)} unique truncated structures (incl. 8 ladder); jobs {2 * len(uniq)}", flush=True)
    jobs = [(s, sd, 4 if a.quick else 12) for s in uniq for sd in (7, 11)]
    import os
    if a.reuse and os.path.exists("reports/e113c_raw.csv"): R = pd.read_csv("reports/e113c_raw.csv"); print("reusing reports/e113c_raw.csv", flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as ex: res = [r for r in ex.map(one, jobs, chunksize=1) if r]
        R = pd.DataFrame(res)
        if not a.ladder_only and not a.quick: R.to_csv("reports/e113c_raw.csv", index=False)
    piv = {k: R.pivot(index="can", columns="seed", values=k) for k in ("dE", "lumo", "q_c2", "fplus_c2")}
    mean = pd.DataFrame({k: piv[k].mean(axis=1) for k in piv}); sd = pd.DataFrame({k: (piv[k][7] - piv[k][11]).abs() / np.sqrt(2) for k in piv})
    lad = {n: mean.loc[s] for n, s in LADDER}
    print("reference ladder (dE_sub, LUMO):"); [print(f"  {n:8s} {v['dE']:+.3f} {v['lumo']:+.3f}") for n, v in lad.items()]
    vd = lad["5-NO2"]["dE"] < lad["5-Cl"]["dE"] < lad["5-H"]["dE"] < lad["5-NH2"]["dE"]; vl = lad["5-NO2"]["lumo"] < lad["5-Cl"]["lumo"] < lad["5-H"]["lumo"] < lad["5-NH2"]["lumo"]
    print("VALIDITY dE_sub:", "OK" if vd else "FAILED", "| LUMO:", "OK" if vl else "FAILED")
    if a.ladder_only: raise SystemExit("ladder-only run finished (validity shown above)")
    g = g.drop(columns=[c for c in ("dE", "lumo", "q_c2", "fplus_c2") if c in g.columns]); d = g.join(mean, on="trunc"); d = d.dropna(subset=["dE"]); y = d["active"].astype(int).to_numpy(); tda = d["tda"].astype(bool).to_numpy()
    sd_used = sd.loc[sorted(set(d["trunc"]))]
    nz = {k: float(sd_used[k].median()) for k in sd_used}
    print("test-retest SD (median over compounds): " + ", ".join(f"{k} {v:.3f}" for k, v in nz.items()) + f" | max dE {sd_used['dE'].max():.3f}")
    n2 = nz["dE"] < 0.05; print("N2 noise criterion (dE_sub median SD < 0.05 eV):", "MET" if n2 else "NOT MET")
    def auc_ci(s):
        au = roc_auc_score(y, s); bs = []
        for _ in range(a.n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) == 2: bs.append(roc_auc_score(y[i], s[i]))
        return au, np.percentile(bs, [2.5, 97.5]), float(np.mean([roc_auc_score(y, s[rng.permutation(len(y))]) >= au for _ in range(2000)]))
    print(f"evaluated {len(d)}: active {int(y.sum())}, TDA {int(tda.sum())}; AUC of the TDA indicator itself {roc_auc_score(y, tda.astype(int)):.3f}")
    rs = {}
    for k, sign in (("dE", -1), ("lumo", -1), ("q_c2", -1), ("fplus_c2", 1)):
        au, ci, pv = auc_ci(sign * d[k].to_numpy()); diff = d.loc[tda, k].median() - d.loc[~tda, k].median(); p3 = mannwhitneyu(d.loc[tda, k], d.loc[~tda, k], alternative="two-sided").pvalue; rs[k] = (au, ci, diff, p3)
        print(f"{k:9s} AUC {au:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] perm p {pv:.4f} | TDA - non-TDA median {diff:+.4f} (MW two-sided p {p3:.4f}) | test-retest SD {nz[k]:.4f}")
    pl = mannwhitneyu(d.loc[tda, "dE"], d.loc[~tda, "dE"], alternative="less").pvalue
    au, ci, diff = rs["dE"][0], rs["dE"][1], rs["dE"][2]
    c1 = n2 and diff <= -0.10 and pl < 0.05 and au >= 0.80 and ci[0] > 0.65
    c2 = n2 and diff > -0.05 and (au <= 0.65 or ci[0] <= 0.5)
    h1 = rs["lumo"][2] <= -0.30 and abs(rs["lumo"][2]) >= 3 * nz["lumo"]
    nt = d[~tda].sort_values("dE"); ranks = [int(np.where(nt["active"].to_numpy())[0][i]) + 1 for i in range(int(nt["active"].sum()))] if nt["active"].any() else []
    print(f"descriptive: ranks of the non-TDA actives by dE_sub among {len(nt)} non-TDA (1 = most reactive): {ranks}")
    print("\nREADING dE_sub:", "C1 the series ring is intrinsically more reactive" if c1 else "C2 not more reactive" if c2 else "inconclusive" + ("" if n2 else " (descriptor too noisy)"), "| validity:", "ok" if (vd and vl) else "FAILED")
    print("READING hint H1 (thiadiazole amide lowers the ring LUMO):", "SUPPORTED" if h1 else "not supported")
    d.to_csv("reports/e113c_descriptors.csv", index=False); sd.to_csv("reports/e113c_testretest_sd.csv")
if __name__ == "__main__": main()
