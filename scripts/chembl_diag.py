#!/usr/bin/env python
"""
E44 diagnostics 1-3 (no model change, nothing retrained, plain C2 fitted once on dev HTS as in E33 BASE).
Declared in docs/experiment_log.md BEFORE this script was run.
G-C = ChEMBL class 'opener_potent' with max Tanimoto (Morgan r2, 2048) to HTS positives < 0.40 AND Murcko scaffold absent from the HTS set (inventory definition; expected 46 compounds); clusters = generic Murcko scaffolds (expected 15).
  D1  plain C2 on G-C vs PROPERTY-MATCHED MLSMR-style decoys (unused AID 2239 inactives + locked-split negatives, 50 nearest per positive on 8 z-scored properties, hardest first) - the same procedure as the patent tests. Also C2 and B0 on the ZINC decoys (kv7_decoys.csv) as the E33 sanity check (BASE 0.540).
  D2  B0 (8-property logistic regression trained on dev HTS) on G-C vs the ZINC decoys; property medians per group.
  D3  audit of the ChEMBL benchmark file (descriptive; no verdict).
Usage: python scripts/chembl_diag.py [--workers 4] [--n-boot 5000] [--per-pos 50]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import share
from gc_v2_decoys import props
from icagen_eval import MG, boot, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
ik = lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]
mol = lambda s: Chem.MolFromSmiles(s) if isinstance(s, str) else None


def murcko(s, generic=False):
    sc = MurckoScaffold.GetScaffoldForMol(mol(s))
    if generic:
        sc = MurckoScaffold.MakeScaffoldGeneric(sc)
    return Chem.MolToSmiles(sc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)

    # ---------- D3 audit of the benchmark file ----------
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    print("== D3 AUDIT of kv7_benchmark_compounds.csv ==")
    print("columns:", list(bm.columns))
    print("rows:", len(bm))
    print(bm["class"].value_counts().to_string())
    bm = bm[[mol(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    bm["ik"] = [ik(s) for s in bm["smiles"]]
    print("duplicate structures (same 14-char InChIKey) per class:")
    print(bm.groupby("class")["ik"].apply(lambda s: int(s.duplicated().sum())).to_string())
    both = bm.groupby("ik")["class"].nunique()
    print("structures present in more than one class:", int((both > 1).sum()))
    if "assays" in bm.columns:
        ex = bm.assign(assay=bm["assays"].astype(str).str.split(";")).explode("assay")
        for cl_, g in ex.groupby("class"):
            vc = g["assay"].value_counts()
            print(f"\nassays used by class {cl_}: {len(vc)} distinct assay ids; top 8: {vc.head(8).to_dict()}; share of rows in the top 6: {vc.head(6).sum() / max(len(g), 1):.2f}")
    if "site_hint" in bm.columns:
        print("\n[site_hint] by class:")
        print(bm.groupby("class")["site_hint"].apply(lambda s: s.astype(str).value_counts().head(8).to_dict()).to_string())
    for c in bm.columns:
        lc = c.lower()
        if c in ("smiles", "class", "ik", "inchikey", "assays", "n_assays", "site_hint", "murcko_scaffold"):
            continue
        if any(k in lc for k in ("target", "channel", "assay", "type", "relation", "unit", "source", "doc", "organism", "mutant", "cell", "method", "confidence")):
            print(f"\n[{c}] by class (top values):")
            print(bm.groupby("class")[c].apply(lambda s: s.astype(str).value_counts().head(6).to_dict()).to_string())
        elif pd.api.types.is_numeric_dtype(bm[c]):
            print(f"\n[{c}] numeric summary by class:")
            print(bm.groupby("class")[c].describe()[["count", "min", "50%", "max"]].to_string())
    pot = bm[bm["class"] == "opener_potent"].drop_duplicates("ik").reset_index(drop=True)
    f = [MG.GetFingerprint(mol(s)) for s in pot["smiles"]]
    dist = [1 - x for i in range(1, len(f)) for x in DataStructs.BulkTanimotoSimilarity(f[i], f[:i])]
    print(f"\nopener_potent unique structures: {len(pot)}; independent series (Butina 0.50): {len(Butina.ClusterData(dist, len(f), 0.5, isDistData=True))}; generic Murcko scaffolds: {len({murcko(s, True) for s in pot['smiles']})}")
    bm.to_csv(R / "chembl_audit_rows.csv", index=False)

    # ---------- G-C ----------
    hs = [s for s in sp["smiles_std"] if isinstance(s, str) and mol(s) is not None]
    hp = [MG.GetFingerprint(mol(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and mol(s) is not None]
    hscaf = {murcko(s) for s in hs}
    pot["max_sim"] = [max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(mol(s)), hp)) for s in pot["smiles"]]
    gc = pot[(pot["max_sim"].to_numpy() < 0.40) & np.array([murcko(s) not in hscaf for s in pot["smiles"]])].reset_index(drop=True)
    gcs = list(gc["smiles"])
    lab = pd.factorize(pd.Series([murcko(s, True) for s in gcs]))[0]
    print(f"\nG-C: {len(gcs)} compounds (inventory: 46), {lab.max() + 1} generic-scaffold clusters (inventory: 15)")

    dc = pd.read_csv(P / "kv7_decoys.csv")
    scol = [c for c in dc.columns if "smiles" in c.lower()][0]
    zinc = [s for s in dc[scol] if mol(s) is not None]
    print(f"ZINC decoys: {len(zinc)} (inventory: 2,420); decoy file columns: {list(dc.columns)}")

    # ---------- models: plain C2 and B0, fitted once on dev HTS ----------
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    model = fit(matrix(counts, desc, keep), y, par)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    c2 = lambda smi: model.predict_proba(matrix(*compute_features(list(smi), a.workers), keep))[:, 1]
    bb = lambda smi: b0.decision_function(scal.transform(props(list(smi))))

    # ---------- MLSMR-style pool (as in the patent tests) ----------
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and mol(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pp, pm_all = props(gcs), props(pool)
    sc = StandardScaler().fit(np.vstack([pp, pm_all]))
    zp, zm = sc.transform(pp), sc.transform(pm_all)
    used = np.zeros(len(pool), bool)
    k = min(a.per_pos, max(1, len(pool) // (2 * len(gcs))))
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(gcs))])
    own = {}
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:k]
        used[idx] = True
        own[int(i)] = idx
    print(f"MLSMR-style pool {len(pool)}; {k} matched decoys per G-C positive")

    c_pos, b_pos = c2(gcs), bb(gcs)
    c_pool, b_pool = c2(pool), bb(pool)
    c_zn, b_zn = c2(zinc), bb(zinc)
    mem = np.arange(len(gcs))

    def report(name, sp_, sd_, decfun):
        per = np.array([share(sp_[i], sd_[decfun(i)]) for i in mem])
        m = cw_mean(per, lab, mem)
        lo, hi = boot(per, lab, mem, a.n_boot, rng)
        print(f"{name:52s} cw-AUC {m:.3f} [{lo:.3f}, {hi:.3f}]  plain {per.mean():.3f}")
        return m, lo, hi, per.mean()

    allz = np.arange(len(zinc))
    print("\n== D1 / D2 results (cluster-weighted AUC, generic-scaffold clusters, bootstrap over clusters) ==")
    zc = report("C2 vs ZINC decoys (E33 BASE sanity, expect ~0.54)", c_pos, c_zn, lambda i: allz)
    zb = report("B0 vs ZINC decoys  (D2: source bias)", b_pos, b_zn, lambda i: allz)
    mc = report("C2 vs property-matched MLSMR-style decoys (D1)", c_pos, c_pool, lambda i: own[i])
    mb = report("B0 vs property-matched MLSMR-style decoys (match check)", b_pos, b_pool, lambda i: own[i])

    names = [f"p{j}" for j in range(pp.shape[1])]
    zp_all = props(zinc)
    tab = pd.DataFrame({"G-C": np.median(pp, 0), "ZINC decoys": np.median(zp_all, 0), "matched MLSMR": np.median(pm_all[np.concatenate([own[i] for i in mem])], 0),
                        "HTS positives": np.median(props(list(sp.loc[sp["label"] == 1, "smiles_std"].dropna())), 0)}, index=names)
    print("\nMedian of the 8 properties (column order of gc_v2_decoys.props):")
    print(tab.round(2).to_string())

    print("\n== PRE-DECLARED READING ==")
    if mb[3] > 0.58:
        v1 = "no verdict (matching inadequate: B0 plain AUC on matched decoys > 0.58)"
    elif mc[0] >= 0.65 and mc[1] > 0.5:
        v1 = "G-C WAS MISLEADING: the 0.54 is largely a decoy artefact; E33 to be rerun against matched decoys (E44b)"
    elif mc[0] < 0.60:
        v1 = "0.54 is NOT a decoy artefact: plain C2 does not rank novel ChEMBL openers above matched decoys"
    else:
        v1 = "INCONCLUSIVE (C2 between 0.60 and 0.65, or lower bound not above 0.5)"
    if zb[0] >= 0.65 and zb[1] > 0.5:
        v2 = "LARGE source bias: G-C partly measures literature style (B0 alone separates it from ZINC)"
    elif zb[0] <= 0.58:
        v2 = "small source bias (B0 alone barely separates G-C from ZINC)"
    else:
        v2 = "INCONCLUSIVE source bias (B0 between 0.58 and 0.65, or lower bound not above 0.5)"
    print("D1:", v1)
    print("D2:", v2)
    print("D3: descriptive audit above; no verdict. Saved reports/chembl_audit_rows.csv")
    print("REMINDER (declared in E44): variant tests (D4) use the role freeze - Icagen + G-C for development, Angelini (S2, S3, S5a, S5b) for ONE final confirmation per surviving variant; Biohaven descriptive.")
    (R / "chembl_diag.json").write_text(json.dumps({"c2_zinc": zc, "b0_zinc": zb, "c2_matched": mc, "b0_matched": mb, "D1": v1, "D2": v2}, indent=2, default=float))


if __name__ == "__main__":
    main()
