#!/usr/bin/env python
"""
E119 (declared in docs/experiment_log.md BEFORE it is run): does a NARROWER 'activated 2-sulfonylpyrimidine' definition (Pichon 2023 SAR) generalise beyond the series, and does the Pichon SAR order the promiscuity of 2-sulfonylpyrimidines in the MLSMR library?
Library: AID 2239 table (as E80/E118). Pyrimidine ring = c1ncccn1; C2 carries X: SULF [#6]S(=O)(=O)-, THIO [#6][SX2]-, HAL F/Cl/Br/I, AMOH N or O (amino, hydroxy, alkoxy). Fused ring systems at C4-C5-C6 are excluded (class FUSED).
Activation class (fixed in the declaration): STRONG = C5 nitro / CF3 / CN / carbonyl; DONOR = C5 N, O or S substituent (or, with no EWG anywhere, a donor at C4/C6); MOD = C5 halogen or a strong EWG (nitro/CF3/CN/carbonyl) at C4 or C6; NEUTRAL = rest (H, alkyl, aryl).
Series = E80 core (5-Cl-2-sulfonylpyrimidine-4-carboxamide, 58) is reported separately and excluded from the tests.
Reuses the E117/E118 PubChem cache (new requests only for new compounds), the E117b assay-name rule, and reports/e118_flag_compounds.csv for the control groups SULF_CTRL and BG.
Usage: python scripts\\e119_activated_sulfonylpyrimidines.py [--n-sample 80] [--no-net]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import mannwhitneyu, spearmanr

from common import DIRS, ensure_directories
from e117_promiscuity import fetch
from e118_reactive_flag import frac
from e117b_cellfree import klass
from pubchem_kcnq2_fetch import outcome, table

RDLogger.DisableLog("rdApp.*")
XPAT = {
    "SULF": "[#6][SX4](=O)(=O)c1ncccn1",
    "THIO": "[#6][SX2]c1ncccn1",
    "HAL": "[F,Cl,Br,I]c1ncccn1",
    "AMOH": "[NX3,OX2;!$(*S);!$(*[#6]=O)]c1ncccn1",
}
XPAT = {k: Chem.MolFromSmarts(v) for k, v in XPAT.items()}
SERIES = Chem.MolFromSmarts("O=C([NX3])c1nc([SX4](=O)(=O)[#6])ncc1Cl")
ORDER = {"STRONG": 3, "MOD": 2, "NEUTRAL": 1, "DONOR": 0}
SEED = 2026


def subst(mol, atom, ring):
    """class of the substituent(s) on a ring carbon: H, FUSED, HAL, STRONG, DONOR, WEAK (priority: FUSED, STRONG, DONOR, HAL, WEAK)"""
    out = set()
    for nb in atom.GetNeighbors():
        if nb.GetIdx() in ring:
            continue
        if nb.GetIsAromatic() and mol.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx()).IsInRing():
            out.add("FUSED")
            continue
        z = nb.GetAtomicNum()
        if z in (9, 17, 35, 53):
            out.add("HAL")
        elif z == 7 and any(n.GetAtomicNum() == 8 for n in nb.GetNeighbors()) and nb.GetFormalCharge() == 1:
            out.add("STRONG")
        elif z == 7 and sum(1 for b in nb.GetBonds() if b.GetBondTypeAsDouble() == 3) == 0 and not nb.GetIsAromatic():
            out.add("DONOR")
        elif z == 7:
            out.add("DONOR")
        elif z in (8, 16):
            out.add("DONOR")
        elif z == 6:
            if any(b.GetBondTypeAsDouble() == 3 for b in nb.GetBonds()):
                out.add("STRONG")  # nitrile
            elif sum(1 for n in nb.GetNeighbors() if n.GetAtomicNum() == 9) >= 3:
                out.add("STRONG")  # CF3
            elif any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(nb).GetAtomicNum() == 8 for b in nb.GetBonds()):
                out.add("STRONG")  # carbonyl
            else:
                out.add("WEAK")
        else:
            out.add("WEAK")
    if not out:
        return "H"
    for k in ("FUSED", "STRONG", "DONOR", "HAL", "WEAK"):
        if k in out:
            return k
    return "WEAK"


def classify(mol):
    """-> (X, activation class) or None"""
    for x, p in XPAT.items():
        mt = mol.GetSubstructMatches(p)
        if not mt:
            continue
        ring = list(mt[0][-6:])  # c2, n, c4/6, c5, c6/4, n
        rs = set(ring)
        c46 = [mol.GetAtomWithIdx(ring[2]), mol.GetAtomWithIdx(ring[4])]
        c5 = mol.GetAtomWithIdx(ring[3])
        s5 = subst(mol, c5, rs)
        s46 = [subst(mol, a, rs) for a in c46]
        if s5 == "FUSED" or "FUSED" in s46:
            return x, "FUSED"
        if s5 == "STRONG":
            return x, "STRONG"
        if s5 == "DONOR":
            return x, "DONOR"
        if s5 == "HAL" or "STRONG" in s46:
            return x, "MOD"
        if "DONOR" in s46:
            return x, "DONOR"
        return x, "NEUTRAL"
    return None


def perm_p(fo, ct, rng):
    allv = np.r_[fo, ct]
    obs = np.median(fo) - np.median(ct)
    return float((sum(np.median(q[:len(fo)]) - np.median(q[len(fo):]) >= obs for q in (rng.permutation(allv) for _ in range(10000))) + 1) / 10001)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-sample", type=int, default=80)
    ap.add_argument("--pause", type=float, default=0.3)
    ap.add_argument("--no-net", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    raw = table(2239, ext)
    raw["out"] = outcome(raw)
    raw["PUBCHEM_CID"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["PUBCHEM_CID"]).drop_duplicates("PUBCHEM_CID")
    raw["cid"] = raw["PUBCHEM_CID"].astype(int)
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    rows = []
    for i, (cid, s, o) in enumerate(zip(raw["cid"], raw[smi_col], raw["out"])):
        if i % 50000 == 0:
            print(f"  scanned {i}/{len(raw)}", flush=True)
        if not isinstance(s, str) or ("n" not in s and "N" not in s):  # depositor SMILES are often Kekule (upper case N), so test both
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        c = classify(m)
        if c is None:
            continue
        rows.append(dict(cid=cid, X=c[0], act=c[1], series=m.HasSubstructMatch(SERIES), primary_active=(o == "active")))
    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit("no 2-X-pyrimidines found in the library: check the SMARTS / SMILES column before going on")
    print("\n== library counts (X x activation class; series separately)")
    print(d[~d["series"]].groupby(["X", "act"]).size().unstack(fill_value=0).to_string())
    print("series members:", int(d["series"].sum()))
    print("Kv7.2 primary-active rate (non-series) per X x class:")
    print((d[~d["series"]].groupby(["X", "act"])["primary_active"].agg(["sum", "size"])).to_string())
    rng = np.random.default_rng(SEED)
    d = d[d["act"] != "FUSED"]
    pick = []
    for (x, act), g in d[~d["series"]].groupby(["X", "act"]):
        pick += [(int(c), x, act) for c in (rng.choice(g["cid"].to_numpy(), size=min(a.n_sample, len(g)), replace=False) if len(g) else [])]
    cf = R / "e117_assaysummary_cache.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}
    for i, (cid, x, act) in enumerate(pick):
        fetch(cid, cache, a.pause, not a.no_net)
        if i % 25 == 0:
            cf.write_text(json.dumps(cache))
            print(f"  fetched {i}/{len(pick)}", flush=True)
    cf.write_text(json.dumps(cache))
    out = []
    for cid, x, act in pick:
        fb, nb = frac(cache, cid, lambda nm: klass(nm) == "BIOCH")
        fa, na = frac(cache, cid, lambda nm: True)
        out.append(dict(cid=cid, X=x, act=act, f_bioch=fb, n_bioch=nb, f_all=fa, n_all=na))
    t = pd.DataFrame(out)
    t.to_csv(R / "e119_compounds.csv", index=False)
    k = t[t["n_bioch"] >= 10]
    print("\n== cell-free (BIOCH) median active fraction per X x class (n kept >= 10 cell-free assays)")
    for (x, act), g in k.groupby(["X", "act"]):
        print(f"  {x:5s} {act:8s} n={len(g):3d}  median {g['f_bioch'].median():.4f}  mean {g['f_bioch'].mean():.4f}")
    ser = pd.read_csv(R / "e117_promiscuity.csv")
    sg = ser[ser["group"].isin(["SUL_TDA", "SUL_OTH"])]
    sv = [frac(cache, c, lambda nm: klass(nm) == "BIOCH")[0] for c in sg["cid"]]
    print(f"  (reference: the series, {len(sg)} compounds, MOD class: median {np.nanmedian(sv):.4f})")
    e118 = pd.read_csv(R / "e118_flag_compounds.csv")
    e118 = e118[(e118["n_bioch"] >= 10) & e118["group"].isin(["SULF_CTRL", "BG"])]
    ctl = e118["f_bioch"].to_numpy()
    cm = {g: float(np.median(e118.loc[e118["group"] == g, "f_bioch"])) for g in ("SULF_CTRL", "BG")}
    res = {}
    # PH3
    act = k[(k["X"] == "SULF") & k["act"].isin(["STRONG", "MOD"])]["f_bioch"].to_numpy()
    if len(act) >= 20:
        ref = max(cm.values())
        p = perm_p(act, ctl, rng)
        met = np.median(act) >= 2 * ref and np.median(act) >= 0.02 and p < 0.05
        print(f"\nPH3 activated non-series sulfones (n={len(act)}): median {np.median(act):.4f} vs max(SULF_CTRL {cm['SULF_CTRL']:.4f}, BG {cm['BG']:.4f}); ratio {np.median(act) / ref if ref > 0 else float('inf'):.2f}; permutation p {p:.4f}: {'MET' if met else 'NOT MET'}")
        res["PH3"] = bool(met)
    else:
        print(f"\nPH3 too few activated non-series sulfones kept ({len(act)} < 20): CANNOT BE RESOLVED")
        res["PH3"] = None
    # PH1
    s = k[k["X"] == "SULF"]
    cl = [c for c in ORDER if (s["act"] == c).sum() >= 10]
    if len(cl) >= 3:
        ss = s[s["act"].isin(cl)]
        rho, p = spearmanr(ss["act"].map(ORDER), ss["f_bioch"])
        met = rho >= 0.30 and p < 0.05
        print(f"PH1 Pichon ordering (classes {cl}, n={len(ss)}): Spearman rho {rho:+.3f}, p {p:.4f}: {'SUPPORTED' if met else 'NOT SUPPORTED'}")
        res["PH1"] = bool(met)
    else:
        print(f"PH1 fewer than 3 classes with >= 10 compounds ({cl}): CANNOT BE RESOLVED")
        res["PH1"] = None
    # PH2
    sa = k[(k["X"] == "SULF") & k["act"].isin(["STRONG", "MOD"])]["f_bioch"].to_numpy()
    na = k[(k["X"] != "SULF") & k["act"].isin(["STRONG", "MOD"])]["f_bioch"].to_numpy()
    if len(sa) >= 20 and len(na) >= 20:
        pu = mannwhitneyu(sa, na, alternative="greater").pvalue
        r = np.median(sa) / np.median(na) if np.median(na) > 0 else float("inf")
        met = r >= 2 and np.median(sa) >= 0.02 and pu < 0.05
        print(f"PH2 sulfone is the leaving group (activated classes): sulfone median {np.median(sa):.4f} (n={len(sa)}) vs 2-THIO/HAL/AMOH {np.median(na):.4f} (n={len(na)}); ratio {r:.2f}; MW one-sided p {pu:.4f}: {'SUPPORTED' if met else 'NOT SUPPORTED'}")
        res["PH2"] = bool(met)
    else:
        print(f"PH2 too few compounds (sulfone {len(sa)}, other {len(na)}): CANNOT BE RESOLVED")
        res["PH2"] = None
    print("\nDECISION (as declared): " + ("ADOPT the 'activated 2-sulfonylpyrimidine' flag as an annotation (never a deletion, no down-weight)" if res["PH3"] else "no flag adopted"))
    (R / "e119_result.json").write_text(json.dumps(res, default=str, indent=1))


if __name__ == "__main__":
    main()
