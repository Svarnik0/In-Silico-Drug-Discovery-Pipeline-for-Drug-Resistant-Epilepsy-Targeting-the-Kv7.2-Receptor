#!/usr/bin/env python
"""
E122 (declared in docs/experiment_log.md BEFORE it is run): calibrate our GFN2-xTB reactivity descriptors against the GSH rate constants MEASURED by Pichon et al. 2023 (Bioconjugate Chem 34:1679), then estimate rate constants for the sulfonylpyrimidine series and the E119 sulfones.
Calibration set (rate constants at pH 7.0 as stated in the main text; sulfones truncated to methyl as in the paper): parent 1.2e-2; 5-COOMe 9900; 4-CF3 21; quinazoline 2.8e-2; methylsulfonylbenzothiazole (MSBT) 0.23; 6-nitro-MSBT 1200; 1-phenyl-5-methylsulfonyltetrazole 4.3; 5-phenyl-2-methylsulfonyl-1,3,4-oxadiazole 160; 4,6-dimethyl-2-methylsulfonylnicotinonitrile and 4,6-dimethyl-2-methylsulfonyl-3-nitropyridine about 5x below the parent (2.4e-3, stated only as 'ca. 5 times less reactive'); 5-NH2 and 5-OMe: censored, k < 5e-5.
Descriptors (E113c protocol: 12 ETKDG conformers per species, two embedding seeds 7 and 11, lowest-energy conformer, thioether = lowest of sulfone-derived and own conformers): dE_sub = E(thioether) - E(sulfone) (PRIMARY), LUMO energy (SECONDARY).
Needs tblite and ase; scripts\\e113_snar_desc.py next to this file; reads reports\\e113c_descriptors.csv (series) and reports\\e119_compounds.csv + the AID 2239 table (the 44 non-series sulfones).
Usage: python scripts\\e122_pichon_calibration.py [--workers 6] [--quick] [--n-conf 12]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.stats import spearmanr
from ase import Atoms
from ase.optimize import LBFGS
from tblite.ase import TBLite
from tblite.interface import Calculator
sys.path.insert(0, str(Path(__file__).parent))
from common import DIRS
RDLogger.DisableLog("rdApp.*")
EV, BOHR = 27.211386, 0.529177210903
GEN = Chem.MolFromSmarts("[CX4][SX4](=O)(=O)c:n")
CF3FAM = Chem.MolFromSmarts("FC(F)(F)c1cc(-[#6;a])nc(n1)S(=O)(=O)[#6]")
# name, SMILES, k (M-1 s-1) or None, censored upper bound or None
CAL = [("parent 4q", "CS(=O)(=O)c1ncccn1", 1.2e-2, None), ("5-COOMe 4y", "CS(=O)(=O)c1ncc(C(=O)OC)cn1", 9900.0, None),
       ("4-CF3 4l", "CS(=O)(=O)c1nccc(C(F)(F)F)n1", 21.0, None), ("quinazoline 20", "CS(=O)(=O)c1ncc2ccccc2n1", 2.8e-2, None),
       ("MSBT 9", "CS(=O)(=O)c1nc2ccccc2s1", 0.23, None), ("6-NO2-MSBT 10", "CS(=O)(=O)c1nc2ccc([N+](=O)[O-])cc2s1", 1200.0, None),
       ("tetrazole 7", "CS(=O)(=O)c1nnnn1-c1ccccc1", 4.3, None), ("oxadiazole 8", "CS(=O)(=O)c1nnc(-c2ccccc2)o1", 160.0, None),
       ("nicotinonitrile 11", "CS(=O)(=O)c1nc(C)cc(C)c1C#N", 2.4e-3, None), ("nitropyridine 12", "CS(=O)(=O)c1nc(C)cc(C)c1[N+](=O)[O-]", 2.4e-3, None),
       ("5-NH2 4m", "CS(=O)(=O)c1ncc(N)cn1", None, 5e-5), ("5-OMe 4n", "CS(=O)(=O)c1ncc(OC)cn1", None, 5e-5)]


def trunc(smi):
    """truncate the sulfone alkyl group to methyl; None if it cannot be done cleanly (R in a ring, no match)"""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    for h in m.GetSubstructMatches(GEN):
        c, s_ = h[0], h[1]
        if m.GetAtomWithIdx(c).IsInRing():
            continue
        rw = Chem.RWMol(m)
        for n in [x.GetIdx() for x in rw.GetAtomWithIdx(c).GetNeighbors() if x.GetIdx() != s_]:
            rw.RemoveBond(c, n)
        frags = Chem.GetMolFrags(rw, asMols=False)
        keep = next((set(f) for f in frags if s_ in f), None)
        if keep is None or c not in keep:
            continue
        for i in sorted((i for i in range(rw.GetNumAtoms()) if i not in keep), reverse=True):
            rw.RemoveAtom(i)
        try:
            mm = rw.GetMol()
            Chem.SanitizeMol(mm)
            out = Chem.MolToSmiles(mm)
            return out if Chem.MolFromSmiles(out) is not None and Chem.MolFromSmiles(out).HasSubstructMatch(GEN) else None
        except Exception:
            continue
    return None


def relax(at):
    at.calc = TBLite(method="GFN2-xTB", verbosity=0)
    LBFGS(at, logfile=None).run(fmax=0.05, steps=400)
    return float(at.get_potential_energy())


def one(job):
    smi, seed, nconf = job
    m0 = Chem.MolFromSmiles(smi)
    h = m0.GetSubstructMatch(GEN)
    o1, o2 = h[2], h[3]
    m = Chem.AddHs(m0)
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=nconf, randomSeed=seed))
    z = [a.GetAtomicNum() for a in m.GetAtoms()]
    best = None
    for cid in cids:
        at = Atoms(numbers=z, positions=m.GetConformer(cid).GetPositions())
        try:
            e = relax(at)
        except Exception:
            continue
        if best is None or e < best[0]:
            best = (e, at.copy())
    if best is None:
        return None
    es, at = best
    keep = [i for i in range(len(at)) if i not in (o1, o2)]
    thio = Atoms(numbers=at.get_atomic_numbers()[keep], positions=at.get_positions()[keep])
    et = relax(thio)
    tw = Chem.RWMol(Chem.MolFromSmiles(smi))
    for i in sorted((o1, o2), reverse=True):
        tw.RemoveAtom(i)
    tm = tw.GetMol()
    Chem.SanitizeMol(tm)
    tm = Chem.AddHs(tm)
    tz = [x.GetAtomicNum() for x in tm.GetAtoms()]
    for cid in list(AllChem.EmbedMultipleConfs(tm, numConfs=nconf, randomSeed=seed)):
        tat = Atoms(numbers=tz, positions=tm.GetConformer(cid).GetPositions())
        try:
            et = min(et, relax(tat))
        except Exception:
            continue
    c = Calculator("GFN2-xTB", at.get_atomic_numbers(), at.get_positions() / BOHR)
    c.set("verbosity", 0)
    r = c.singlepoint()
    en, occ = np.array(r["orbital-energies"]) * EV, np.array(r["orbital-occupations"])
    return dict(can=smi, seed=seed, dE=et - es, lumo=float(en[occ < 1e-3].min()))


def loo(x, y):
    pred = np.zeros(len(x))
    for i in range(len(x)):
        m = np.ones(len(x), bool)
        m[i] = False
        b, a = np.polyfit(x[m], y[m], 1)
        pred[i] = a + b * x[i]
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-conf", type=int, default=12)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    R = DIRS["reports"]
    n_conf = 4 if a.quick else a.n_conf
    # ---- E119 non-series sulfones: truncated structures ----
    from pubchem_kcnq2_fetch import table
    raw = table(2239, R.parent / "data" / "external" / "pubchem")
    raw["cid"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["cid"]).drop_duplicates("cid")
    raw["cid"] = raw["cid"].astype(int)
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    e119 = pd.read_csv(R / "e119_compounds.csv").query("X == 'SULF'")
    sm = raw.set_index("cid")[smi_col]
    rows, nfail = [], 0
    for cid, act in zip(e119["cid"], e119["act"]):
        s = sm.get(int(cid))
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        t = trunc(Chem.MolToSmiles(m)) if m is not None else None
        if t:
            rows.append(dict(cid=int(cid), act=act, fam="CF3-aryl" if m.HasSubstructMatch(CF3FAM) else "other", trunc=t))
        else:
            nfail += 1
    g = pd.DataFrame(rows)
    print(f"non-series sulfones truncated: {len(g)}; could not be truncated cleanly (skipped): {nfail}")
    uniq = sorted({s for _, s, _, _ in CAL} | set(g["trunc"]))
    if a.quick:
        uniq = sorted({s for _, s, _, _ in CAL})[:3]
    print(f"calibration {len(CAL)} compounds; non-series sulfones {len(g)} -> {g['trunc'].nunique()} unique truncated; jobs {2 * len(uniq)}", flush=True)
    jobs = [(s, sd, n_conf) for s in uniq for sd in (7, 11)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for r in ex.map(one, jobs, chunksize=1) if r]
    Rr = pd.DataFrame(res)
    Rr.to_csv(R / "e122_raw.csv", index=False)
    mean = Rr.groupby("can")[["dE", "lumo"]].mean()
    cal = pd.DataFrame([dict(name=n, smi=s, k=k, ub=ub) for n, s, k, ub in CAL])
    cal = cal.join(mean, on="smi")
    cal["logk"] = np.log10(cal["k"])
    unc = cal[cal["k"].notna()].dropna(subset=["dE"])
    cen = cal[cal["ub"].notna()].dropna(subset=["dE"])
    print("\n== calibration table (measured k from Pichon 2023)")
    print(cal[["name", "k", "ub", "dE", "lumo"]].to_string(index=False))
    out = {}
    for desc in ("dE", "lumo"):
        x, y = unc[desc].to_numpy(), unc["logk"].to_numpy()
        if len(x) < 8:
            print(f"{desc}: fewer than 8 calibration compounds computed; stop")
            continue
        rho = spearmanr(x, y)[0]
        b, a0 = np.polyfit(x, y, 1)
        lo = loo(x, y)
        rmse = float(np.sqrt(np.mean((lo - y) ** 2)))
        cpred = (a0 + b * cen[desc].to_numpy()) if len(cen) else np.array([])
        ok_c = bool(np.all(cpred <= np.log10(5e-5) + 1.0)) if len(cen) else False
        usable = rho <= -0.85 and rmse <= 1.0 and ok_c
        out[desc] = dict(rho=rho, slope=b, icpt=a0, rmse=rmse, ok_censored=ok_c, usable=usable)
        print(f"\n[{desc}] n={len(x)} Spearman rho {rho:+.3f} (needs <= -0.85); slope {b:+.3f} log10 k per unit; LOO RMSE {rmse:.2f} log10 units (needs <= 1.0); censored 5-NH2/5-OMe predicted log10 k {np.round(cpred, 2)} (must be <= {np.log10(5e-5) + 1.0:.2f}): {ok_c} -> {'USABLE' if usable else 'NOT USABLE'}")
        for (n_, yy, ll) in zip(unc["name"], y, lo):
            print(f"     {n_:20s} measured {yy:+.2f}  LOO prediction {ll:+.2f}")
    use = "dE" if out.get("dE", {}).get("usable") else ("lumo" if out.get("lumo", {}).get("usable") else None)
    print("\nDECISION (as declared): " + (f"calibration usable with descriptor {use}" + (" (SECONDARY; primary dE failed)" if use == "lumo" else "") if use else "NOT USABLE: no estimates are reported; the descriptors rank but are not calibrated to measured rates"))
    if use:
        p = out[use]
        ser = pd.read_csv(R / "e113c_descriptors.csv")
        ser["pred"] = p["icpt"] + p["slope"] * ser[use]
        g = g.join(mean, on="trunc")
        g["pred"] = p["icpt"] + p["slope"] * g[use]
        lo_, hi_ = unc[use].min(), unc[use].max()
        print(f"\ncalibrated {use} range {lo_:.3f} to {hi_:.3f}; estimates carry +/- {p['rmse']:.2f} log10 units (LOO RMSE); outside the range they are extrapolations")
        parent = np.log10(1.2e-2)
        rows_out = []
        for lab, v in (("series TDA", ser[ser["tda"].astype(bool)][["pred", use]]), ("series non-TDA", ser[~ser["tda"].astype(bool)][["pred", use]]),
                       ("non-series CF3-aryl family", g[g["fam"] == "CF3-aryl"][["pred", use]]), ("non-series other MOD", g[(g["fam"] != "CF3-aryl") & (g["act"] == "MOD")][["pred", use]]),
                       ("non-series NEUTRAL", g[g["act"] == "NEUTRAL"][["pred", use]]), ("non-series DONOR", g[g["act"] == "DONOR"][["pred", use]])):
            if len(v):
                inr = float(((v[use] >= lo_) & (v[use] <= hi_)).mean())
                print(f"  {lab:28s} n={len(v):3d}  estimated log10 k median {v['pred'].median():+.2f} (k = {10 ** v['pred'].median():.3g} M-1 s-1; {v['pred'].median() - parent:+.1f} log units vs parent)  inside calibrated range {inr:.0%}")
                rows_out.append((lab, len(v), v["pred"].median()))
        d = dict((a_, c_) for a_, b_, c_ in rows_out)
        if "non-series CF3-aryl family" in d and "series TDA" in d:
            q = d["non-series CF3-aryl family"] - np.median(ser["pred"])
            print(f"\nQ: CF3-aryl family minus series (all 58) median estimated log10 k = {q:+.2f} (needs >= +0.50 to say the Kv7.2-inactive family is estimated MORE reactive than the active series): {'MET' if q >= 0.5 else 'NOT MET'}")
        g.drop(columns=["trunc"]).to_csv(R / "e122_nonseries_estimates.csv", index=False)
        ser.to_csv(R / "e122_series_estimates.csv", index=False)


if __name__ == "__main__":
    main()
