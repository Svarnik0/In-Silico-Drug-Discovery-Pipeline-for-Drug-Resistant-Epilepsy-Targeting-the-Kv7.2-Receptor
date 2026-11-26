#!/usr/bin/env python
"""
E118 (declared in docs/experiment_log.md BEFORE it is run): does a reactivity flag (2-sulfonyl azine/azole = SNAr-capable heteroaryl sulfone) generalise beyond the sulfonylpyrimidine series, and is a flag / down-weight justified?
FLAG F: SMARTS [#6]S(=O)(=O)c(:n):[n,s,o]  (sulfonyl on a ring carbon flanked by a ring N and another ring N/S/O; sulfonamides excluded). SERIES = the E80 core (O=C([NX3])c1nc(X)ncc1, X = sulfone, 5-Cl): 58 compounds. FLAG_OUT = F and not the pyrimidine-4-carboxamide core.
SULF_CTRL = [#6]S(=O)(=O)c (aryl sulfone) and not F and not the core. BG = the 300 E117 background compounds.
Parts: A counts in AID 2239; B frequent-hitter generalisation (PubChem, cached; E117 machinery; cell-free assays by the E117b name rule); C Kv7.2 primary-active and parental-cell (AID 2282) rates, F vs not F; D effect on the dev-HTS C2 model (5 random group-fold assignments, out-of-fold).
Usage: python scripts\\e118_reactive_flag.py [--workers 8] [--n-sample 150] [--no-net] [--skip-model]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.metrics import roc_auc_score

from common import DIRS, ensure_directories
from e117_promiscuity import EXCL, fetch
from e117b_cellfree import klass
from pubchem_kcnq2_fetch import outcome, per_cid, table

RDLogger.DisableLog("rdApp.*")
FSM = Chem.MolFromSmarts("[#6]S(=O)(=O)c(:n):[n,s,o]")
ARYL = Chem.MolFromSmarts("[#6]S(=O)(=O)c")
CORE = Chem.MolFromSmarts("O=C([NX3])c1nc([!#1])ncc1")
SERIES = Chem.MolFromSmarts("O=C([NX3])c1nc([SX4](=O)(=O)[#6])ncc1Cl")
SEED = 2026
PEN = 0.25


def cls(m):
    if m.HasSubstructMatch(SERIES):
        return "SERIES"
    if m.HasSubstructMatch(CORE):
        return "CORE_F" if m.HasSubstructMatch(FSM) else "CORE_OTHER"
    if m.HasSubstructMatch(FSM):
        return "FLAG_OUT"
    if m.HasSubstructMatch(ARYL):
        return "SULF_CTRL"
    return "REST"


def frac(cache, cid, sel):
    best = {}
    names = {}
    for aid, o, nm in cache.get(str(cid), []) or []:
        if aid in EXCL or o not in ("active", "inactive"):
            continue
        best[aid] = "active" if (o == "active" or best.get(aid) == "active") else "inactive"
        names[aid] = nm
    use = [v for k, v in best.items() if sel(names[k])]
    return (sum(v == "active" for v in use) / len(use) if use else np.nan), len(use)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-sample", type=int, default=150)
    ap.add_argument("--pause", type=float, default=0.3)
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--skip-model", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R, P = DIRS["reports"], DIRS["processed"]
    ext = R.parent / "data" / "external" / "pubchem"
    raw = table(2239, ext)
    raw["out"] = outcome(raw)
    raw["PUBCHEM_CID"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["PUBCHEM_CID"]).drop_duplicates("PUBCHEM_CID")
    raw["cid"] = raw["PUBCHEM_CID"].astype(int)
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    cl = []
    for i, s in enumerate(raw[smi_col]):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        cl.append(cls(m) if m is not None else "BAD")
        if i % 50000 == 0:
            print(f"  classified {i}/{len(raw)}", flush=True)
    raw["cls"] = cl
    print("\n== A: AID 2239 library counts:", raw["cls"].value_counts().to_dict())
    nF = int((raw["cls"] == "FLAG_OUT").sum())
    ok_A = nF >= 20
    print(f"A: out-of-series flagged compounds {nF} (need >= 20): {'OK' if ok_A else 'TOO FEW, generalisation cannot be tested'}")
    o82 = per_cid(table(2282, ext))
    res = {"A": ok_A, "n_flag_out": nF}

    # ---- C: Kv7.2 screen rates ----
    print("\n== C: Kv7.2 primary screen (AID 2239) and parental-cell counter-screen (AID 2282)")
    raw["flag"] = raw["cls"].isin(["SERIES", "CORE_F", "FLAG_OUT"])
    for g in ("SERIES", "FLAG_OUT", "SULF_CTRL", "REST"):
        x = raw[raw["cls"] == g]
        act = x[x["out"] == "active"]
        t82 = act["cid"].isin(o82.index)
        a82 = act["cid"].map(lambda c: o82.get(c) == "active")
        print(f"  {g:10s} n {len(x):6d}  primary active {len(act):4d} ({100 * len(act) / max(len(x), 1):.2f} %)  of those tested in 2282 {int(t82.sum())}, parental-active {int(a82.sum())}")
    act = raw[(raw["out"] == "active") & raw["cid"].isin(o82.index)].copy()
    act["art"] = act["cid"].map(lambda c: o82.get(c) == "active")
    f_, n_ = act[act["flag"]], act[~act["flag"]]
    rf, rn = f_["art"].mean() if len(f_) else np.nan, n_["art"].mean()
    ratio = rf / rn if rn > 0 else np.nan
    pf = fisher_exact([[int(f_["art"].sum()), int((~f_["art"]).sum())], [int(n_["art"].sum()), int((~n_["art"]).sum())]])[1] if len(f_) else np.nan
    gD = len(f_) >= 10 and ratio >= 1.5 and pf < 0.05
    print(f"D (artefact rate among retested primary actives): flagged {int(f_['art'].sum())}/{len(f_)} = {rf:.2f}, not flagged {int(n_['art'].sum())}/{len(n_)} = {rn:.2f}; ratio {ratio:.2f}; Fisher p {pf:.4f}: {'MET' if gD else 'NOT MET'}")
    res["D"] = bool(gD)

    # ---- B: frequent-hitter generalisation ----
    print("\n== B: frequent-hitter generalisation (PubChem assay summaries)")
    rng = np.random.default_rng(SEED)
    cf = R / "e117_assaysummary_cache.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}
    bg = pd.read_csv(R / "e117_promiscuity.csv")
    bg = bg[bg["group"].isin(["BG", "SUL_TDA", "SUL_OTH", "THIO"])][["cid", "group"]]
    pick = {}
    for g in ("FLAG_OUT", "SULF_CTRL"):
        c = raw.loc[raw["cls"] == g, "cid"].to_numpy()
        pick[g] = list(rng.choice(c, size=min(a.n_sample, len(c)), replace=False)) if len(c) else []
    rows = [(int(c), g) for g, v in pick.items() for c in v] + list(zip(bg["cid"], bg["group"]))
    for i, (cid, g) in enumerate(rows):
        fetch(int(cid), cache, a.pause, not a.no_net)
        if i % 25 == 0:
            cf.write_text(json.dumps(cache))
            print(f"  fetched {i}/{len(rows)}", flush=True)
    cf.write_text(json.dumps(cache))
    out = []
    for cid, g in rows:
        fb, nb = frac(cache, cid, lambda nm: klass(nm) == "BIOCH")
        fa, na = frac(cache, cid, lambda nm: True)
        out.append(dict(cid=cid, group=g, f_bioch=fb, n_bioch=nb, f_all=fa, n_all=na))
    t = pd.DataFrame(out)
    t.to_csv(R / "e118_flag_compounds.csv", index=False)
    res["B"] = False
    for lab, fc, nc in (("cell-free (BIOCH)", "f_bioch", "n_bioch"), ("all assays", "f_all", "n_all")):
        k = t[t[nc] >= 10]
        med = {g: float(np.median(k.loc[k["group"] == g, fc])) if (k["group"] == g).sum() else np.nan for g in ("SERIES_REF", "FLAG_OUT", "SULF_CTRL", "BG", "SUL_TDA", "SUL_OTH", "THIO")}
        print(f"  {lab}: " + "  ".join(f"{g} n={int((k['group'] == g).sum())} med={med[g]:.4f}" for g in ("FLAG_OUT", "SULF_CTRL", "BG", "SUL_TDA", "SUL_OTH", "THIO")))
        fo, ct = k.loc[k["group"] == "FLAG_OUT", fc].to_numpy(), k.loc[k["group"].isin(["SULF_CTRL", "BG"]), fc].to_numpy()
        if len(fo) >= 20 and len(ct) >= 20:
            ref = max(med["SULF_CTRL"], med["BG"])
            allv = np.r_[fo, ct]
            obs = np.median(fo) - np.median(ct)
            p = float((sum(np.median(q[:len(fo)]) - np.median(q[len(fo):]) >= obs for q in (rng.permutation(allv) for _ in range(10000))) + 1) / 10001)
            met = np.median(fo) >= 2 * ref and np.median(fo) >= 0.02 and p < 0.05
            print(f"    FLAG_OUT median {np.median(fo):.4f} vs max(SULF_CTRL, BG) {ref:.4f}; ratio {np.median(fo) / ref if ref > 0 else float('inf'):.2f}; permutation p {p:.4f}: {'MET' if met else 'NOT MET'}")
            if lab.startswith("cell-free"):
                res["B"] = bool(met)
        else:
            print(f"    too few kept (FLAG_OUT {len(fo)}, controls {len(ct)}): INCONCLUSIVE")
    ok_B = res["B"] and ok_A
    print(f"G1 (generalisation, cell-free): {'MET' if ok_B else 'NOT MET'}")

    # ---- model effect ----
    cost = None
    if not a.skip_model:
        print("\n== E: dev-HTS C2 model, out-of-fold, flag effect")
        from transfer_chembl_test import dev_features, fit, matrix
        from scipy.stats import rankdata
        par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
        sp = pd.read_csv(P / "hts_split.csv")
        dev = sp[sp["split"] == "dev"].reset_index(drop=True)
        y = dev["label"].to_numpy().astype(int)
        fl = np.array([(Chem.MolFromSmiles(s) is not None) and (Chem.MolFromSmiles(s).HasSubstructMatch(FSM) or Chem.MolFromSmiles(s).HasSubstructMatch(SERIES)) if isinstance(s, str) else False for s in dev["smiles_std"]])
        print(f"dev compounds {len(dev)}, positives {int(y.sum())}; flagged {int(fl.sum())}, flagged positives {int((fl & (y == 1)).sum())} ({100 * (fl & (y == 1)).sum() / y.sum():.1f} % of positives)")
        counts, desc = dev_features(dev, a.workers)
        keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
        X = matrix(counts, desc, keep)
        gcol = [x for x in dev.columns if "cluster" in x.lower()]
        groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
        ug = np.unique(groups)
        rec = []
        for sd_ in range(5):
            rg = np.random.default_rng(SEED + 13 * sd_)
            gfold = dict(zip(rg.permutation(ug), np.arange(len(ug)) % 5))
            fo = np.array([gfold[g] for g in groups])
            oof = np.zeros(len(y))
            for f5 in range(5):
                te, tr = np.where(fo == f5)[0], np.where(fo != f5)[0]
                oof[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
            full = roc_auc_score(y, oof)
            nof = roc_auc_score(y[~fl], oof[~fl])
            rk = rankdata(oof) / len(oof)
            pen = roc_auc_score(y, rk - PEN * fl)
            top = np.argsort(-oof)[: max(1, len(oof) // 100)]
            rec.append((full, nof, pen, int(fl[top].sum()), len(top), int(y[top].sum()), int((y[top] == 1)[fl[top]].sum())))
            print(f"  assignment {sd_}: AUC all {full:.4f}; flagged removed from evaluation {nof:.4f}; flagged down-weighted (rank - {PEN}) {pen:.4f}; top-1 % ({len(top)}): flagged {int(fl[top].sum())}, positives {int(y[top].sum())} of which flagged {int((y[top] == 1)[fl[top]].sum())}")
        r = np.array(rec, float).mean(axis=0)
        e1 = abs(r[1] - r[0]) <= 0.02
        e2 = (r[0] - r[2]) <= 0.01
        cost = r[0] - r[2]
        print(f"E1 robustness: AUC with flagged compounds removed {r[1]:.4f} vs all {r[0]:.4f} (diff {r[1] - r[0]:+.4f}; headline not carried by the chemotype if |diff| <= 0.02): {'MET' if e1 else 'NOT MET'}")
        print(f"E2 down-weight cost: AUC all {r[0]:.4f} -> down-weighted {r[2]:.4f} (cost {cost:+.4f}; acceptable if <= 0.01): {'MET' if e2 else 'NOT MET'}")
        res["E1"], res["E2"] = bool(e1), bool(e2)
    print("\nDECISION (as declared):")
    flag_ok = ok_A and ok_B
    dw_ok = flag_ok and res["D"] and res.get("E2", False)
    print(f"  FLAG (annotate shortlist entries, never delete): {'ADOPT as an annotation' if flag_ok else 'not adopted'}")
    print(f"  DOWN-WEIGHT (rank penalty {PEN} on flagged compounds in shortlists): {'ADOPT as a shortlist rule' if dw_ok else 'not adopted'}")
    print("  Either way: the HTS model is not retrained, frozen roles are unchanged, no compound is removed.")
    (R / "e118_reactive_flag.json").write_text(json.dumps({k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}, default=float, indent=1))


if __name__ == "__main__":
    main()
