#!/usr/bin/env python
"""
E54b: company-wise test. Does plain C2 rank the 82 novel Angelini positives (WO2024121046, Kv7.2/7.3 patch clamp) above property-matched decoys,
as it ranked the 80 Icagen positives (E53d)? Declared in docs/experiment_log.md BEFORE this script was run. Nothing is retrained.
Positives: reports/e54_source2_parsed_novel.csv (Angelini) and the 80 gate-passed Icagen positives (reports/bindingdb_candidates.csv).
Decoys: unused AID 2239 inactives + locked-split negatives, 50 nearest per positive on 8 z-scored properties, hardest first (as E49/E53d); matched jointly for all 162 positives, each subset is scored against ITS OWN decoys.
Matching check (declared, unchanged): B0 AUC on the matched decoys of the PRIMARY set (Angelini) <= 0.58, else no verdict.
Primary reading (Angelini only, cluster-weighted, series = Butina 0.50 within Angelini), same thresholds as E53d:
  GENERALISES : C2 >= 0.65 AND lower bound > 0.5 AND lower bound without the largest series > 0.5 AND C2 - B0 >= 0.10
  FAILS       : C2 < 0.55 ;  otherwise INCONCLUSIVE.
Cross-company statement (declared): both Angelini and Icagen GENERALISE -> "consistent across 2 companies"; one differs -> "company-dependent"; every statement says "2 companies, 3 families" and that the Angelini channel is Kv7.2/7.3.
Secondary, descriptive only: Angelini positives with max Tanimoto < 0.5 to the 80 Icagen positives; Icagen repeated here (decoys differ slightly from E53d); pooled 162 (series from pooled Butina 0.50) and pooled without its two largest series.
Usage: python scripts/company_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.ML.Cluster import Butina
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def butina(smiles, thr=0.5):
    f = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    d = [1 - x for i in range(1, len(f)) for x in DataStructs.BulkTanimotoSimilarity(f[i], f[:i])]
    lab = np.zeros(len(f), int)
    for k, g in enumerate(Butina.ClusterData(d, len(f), thr, isDistData=True)):
        lab[list(g)] = k
    return lab, f


def share(pos, dec):
    """share of decoys outscored by each positive (ties count half)"""
    dec = np.sort(dec)
    lo, hi = np.searchsorted(dec, pos, "left"), np.searchsorted(dec, pos, "right")
    return (lo + 0.5 * (hi - lo)) / len(dec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    an = pd.read_csv(R / "e54_source2_parsed_novel.csv", dtype=str, keep_default_na=False)
    an = an[[Chem.MolFromSmiles(s) is not None for s in an["smiles"]]].drop_duplicates("smiles").reset_index(drop=True)
    ic = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(ic, "source"), col(ic, "smiles", "bindingdb_smiles", "smiles_std")
    ic = ic[ic[src].isin(PASSED)]
    if "new_positive" in ic.columns:
        ic = ic[ic["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = ic[[Chem.MolFromSmiles(s) is not None for s in ic[smi]]].drop_duplicates(smi).reset_index(drop=True)
    pos = list(an["smiles"]) + list(ic[smi])
    comp = np.array(["Angelini"] * len(an) + ["Icagen"] * len(ic))
    print(f"Positives: Angelini {len(an)} (declared: 82), Icagen {len(ic)} (declared: 80)")
    lab_an, fa = butina(list(an["smiles"]))
    lab_ic, _ = butina(list(ic[smi]))
    lab_all, fall = butina(pos)
    print(f"Series: Angelini alone {lab_an.max() + 1}; Icagen alone {lab_ic.max() + 1}; pooled {lab_all.max() + 1} (sizes {sorted(np.bincount(lab_all).tolist(), reverse=True)})")
    ic_fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in ic[smi]]
    sim_ic = np.array([max(DataStructs.BulkTanimotoSimilarity(f, ic_fps)) for f in fa])
    print(f"Angelini positives with max Tanimoto >= 0.5 to an Icagen positive: {(sim_ic >= 0.5).sum()} of {len(an)}")

    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        mol = standardize(s)
        if mol is not None:
            pool.append(Chem.MolToSmiles(mol))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pp, pm_all = props(pos), props(pool)
    sc = StandardScaler().fit(np.vstack([pp, pm_all]))
    zp, zm = sc.transform(pp), sc.transform(pm_all)
    used = np.zeros(len(pool), bool)
    k = min(a.per_pos, max(1, len(pool) // (2 * len(pos))))
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos))])
    own = {}
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:k]
        used[idx] = True
        own[int(i)] = idx
    print(f"Decoy pool {len(pool)}; {k} matched decoys per positive ({k * len(pos)} in total)")

    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b_pos = b0.decision_function(scal.transform(pp))
    b_dec = b0.decision_function(scal.transform(pm_all))
    pc_, pd_ = compute_features(pos, a.workers)
    mc_, md_ = compute_features(pool, a.workers)
    model = fit(X, y, par)
    c_pos = model.predict_proba(matrix(pc_, pd_, keep))[:, 1]
    c_dec = model.predict_proba(matrix(mc_, md_, keep))[:, 1]

    def per_pos(members, score_pos, score_dec):
        dec = np.concatenate([own[int(i)] for i in members])
        return np.array([share(score_pos[i], score_dec[dec]) for i in members])

    def block(name, members, labels, out):
        members = np.asarray(members)
        c2 = per_pos(members, c_pos, c_dec)
        bb = per_pos(members, b_pos, b_dec)
        full = np.zeros(len(pos))
        fullb = np.zeros(len(pos))
        full[members], fullb[members] = c2, bb
        m, b0m = cw_mean(full, labels, members), cw_mean(fullb, labels, members)
        lo, hi = boot(full, labels, members, a.n_boot, rng)
        print(f"{name:46s}{len(members):4d}{len(np.unique(labels[members])):7d}{m:11.3f}   [{lo:5.3f},{hi:5.3f}]{b0m:8.3f}{m - b0m:+8.3f}   B0 plain {bb.mean():.3f}")
        out[name] = {"n": int(len(members)), "series": int(len(np.unique(labels[members]))), "c2": m, "ci": [lo, hi], "b0": b0m, "b0_plain": float(bb.mean())}
        return m, lo, b0m, bb.mean()

    lab_comp = np.zeros(len(pos), int)          # per-company series labels
    lab_comp[comp == "Angelini"] = lab_an
    lab_comp[comp == "Icagen"] = lab_ic + 10000
    ia, ii = np.where(comp == "Angelini")[0], np.where(comp == "Icagen")[0]
    big_a = np.argmax(np.bincount(lab_an))
    out = {}
    print(f"\n{'set':46s}{'n':>4s}{'series':>7s}{'C2 cw-AUC':>11s}{'95% CI':>18s}{'B0 cw':>8s}{'C2-B0':>8s}")
    m, lo, b0m, b0p = block("PRIMARY Angelini, all series", ia, lab_comp, out)
    m_b, lo_b, _, _ = block("Angelini without the largest series", ia[lab_an != big_a], lab_comp, out)
    block("Angelini, max sim to Icagen < 0.5", ia[sim_ic < 0.5], lab_comp, out)
    mi, loi, b0i, _ = block("Icagen, all series (repeat of E53d)", ii, lab_comp, out)
    big_i = np.argmax(np.bincount(lab_ic))
    _, loi_b, _, _ = block("Icagen without the largest series", ii[lab_ic != big_i], lab_comp, out)
    block("Pooled 162 (pooled series)", np.arange(len(pos)), lab_all, out)
    two = np.argsort(-np.bincount(lab_all))[:2]
    block("Pooled without its two largest series", np.where(~np.isin(lab_all, two))[0], lab_all, out)

    print(f"\nMatching check on the primary set: B0 plain AUC {b0p:.3f} (must be <= 0.58)")
    if b0p > 0.58 and not a.quick:
        raise SystemExit("Matching inadequate (B0 > 0.58): no verdict. The limit is not moved.")
    verdict = lambda c, l, lb, b: "GENERALISES" if (c >= 0.65 and l > 0.5 and lb > 0.5 and c - b >= 0.10) else "FAILS" if c < 0.55 else "INCONCLUSIVE"
    va = verdict(m, lo, lo_b, b0m)
    vi = verdict(mi, loi, loi_b, b0i)
    cross = "consistent across 2 companies" if va == vi == "GENERALISES" else "company-dependent / not established"
    print(f"\n== PRE-DECLARED READING ==\nAngelini: {va}   Icagen (repeat): {vi}   -> {cross}")
    print("Every statement: 2 companies, 3 families; Angelini channel is Kv7.2/7.3 (patch clamp); series overlap between the companies (see the line above).")
    out.update({"verdict_angelini": va, "verdict_icagen_repeat": vi, "cross": cross})
    (R / "company_eval.json").write_text(json.dumps(out, indent=2))
    print("Saved reports/company_eval.json")


if __name__ == "__main__":
    main()
