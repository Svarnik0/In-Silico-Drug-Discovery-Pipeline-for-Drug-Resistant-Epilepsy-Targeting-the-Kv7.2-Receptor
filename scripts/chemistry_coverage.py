#!/usr/bin/env python
"""
E59 (declared in docs/experiment_log.md BEFORE this script is run): is the plain C2 model's performance on external positives a function of CHEMICAL COVERAGE,
i.e. of how similar each external positive is to the HTS positives C2 was trained on?  This tests the "chemistry difference" explanation for the lack of transfer directly.
Nothing is retrained beyond the E54d procedure (C2 fitted on the 60 % dev rows only, as in angelini_eval.py). No locked rows are used.

External positives (pooled, each with its own matched decoys, procedure exactly as E53d/E54d): Icagen (2 patents, new positives), Angelini S2 amides, S3 ureas, S5a, S5b (the
*_parsed_novel.csv files of E54; a set whose file is missing is skipped and named). Series = Butina 0.50 within each set.
Per positive: C2 share of decoys outscored; B0 share; NN share (score = max Tanimoto to the dev HTS positives); max Tanimoto to the dev HTS positives (Morgan r2 2048).
Matching check (declared, as before): pooled B0 plain AUC <= 0.58, else NO VERDICT.
Analyses:
  (1) Spearman rho between max similarity and the C2 share, pooled, with a SERIES-level bootstrap (series resampled, 2,000 draws); also per set.
  (2) bins of max similarity (< 0.30, 0.30-0.40, 0.40-0.50, >= 0.50): n positives, n series, cluster-weighted C2 / NN / B0 AUC with series bootstrap.
  (3) descriptive chemotype overlap: per set, the median max similarity, the share >= 0.40, and the share of positives whose generic Murcko scaffold also occurs among HTS positives.
Declared reading (pooled rho):
  COVERAGE-DEPENDENT   : rho >= 0.30 AND bootstrap lower bound > 0
  COVERAGE-INDEPENDENT : rho < 0.15 AND bootstrap upper bound < 0.30
  otherwise INCONCLUSIVE.
Second declared reading (lowest bin, max similarity < 0.30): C2 ABOVE CHANCE there if its cluster-weighted lower bound > 0.5; otherwise 'not established'.
Every statement carries: external sets are patents from a few companies; analogues within a set are correlated (handled by the series bootstrap, which has few series per set).
Usage: python scripts/chemistry_coverage.py [--workers 4] [--n-boot 2000] [--per-pos 50] [--quick]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold as MS
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from angelini_eval import FILES, load
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
BINS = [(0.0, 0.30), (0.30, 0.40), (0.40, 0.50), (0.50, 1.01)]


def generic_scaffold(smi):
    m = Chem.MolFromSmiles(smi)
    try:
        return Chem.MolToSmiles(MS.MakeScaffoldGeneric(MS.GetScaffoldForMol(m)))
    except Exception:
        return ""


def pooled_rho(x, y, labels, n_boot, rng):
    rho = spearmanr(x, y)[0]
    series = np.unique(labels)
    members = {s: np.where(labels == s)[0] for s in series}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(series, len(series), replace=True)
        idx = np.concatenate([members[s] for s in pick])
        if len(np.unique(x[idx])) > 2 and len(np.unique(y[idx])) > 2:
            out.append(spearmanr(x[idx], y[idx])[0])
    return float(rho), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def analyse(setof, labels, maxsim, c2, nn, b0, n_boot, rng, scaf_shared=None):
    """pure statistics on per-positive arrays (also used by the synthetic smoke test)"""
    out = {}
    rho, lo, hi = pooled_rho(maxsim, c2, labels, n_boot, rng)
    out["pooled_rho"] = [rho, lo, hi]
    print(f"\n(1) Spearman rho(max similarity to HTS positives, C2 share), pooled over {len(c2)} positives in {len(np.unique(labels))} series: {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for s in dict.fromkeys(setof):
        m = setof == s
        if m.sum() > 5 and len(np.unique(labels[m])) >= 2:
            r, l, h = pooled_rho(maxsim[m], c2[m], labels[m], n_boot, rng)
            print(f"    {s:6s} n {m.sum():3d} series {len(np.unique(labels[m])):2d}  rho {r:+.3f} [{l:+.3f}, {h:+.3f}]")
            out[f"rho_{s}"] = [r, l, h]
    reading = "COVERAGE-DEPENDENT" if (rho >= 0.30 and lo > 0) else "COVERAGE-INDEPENDENT" if (rho < 0.15 and hi < 0.30) else "INCONCLUSIVE"
    out["reading"] = reading
    print(f"\n(2) bins of max similarity to HTS positives (cluster-weighted AUC over series; series bootstrap)")
    print(f"    {'bin':12s}{'n':>5s}{'series':>7s}{'C2':>8s}{'95% CI':>17s}{'NN':>8s}{'B0':>8s}{'C2-NN':>8s}")
    low_lb = float("nan")
    for lo_b, hi_b in BINS:
        idx = np.where((maxsim >= lo_b) & (maxsim < hi_b))[0]
        name = f"{lo_b:.2f}-{min(hi_b, 1.0):.2f}"
        if len(idx) < 3 or len(np.unique(labels[idx])) < 2:
            print(f"    {name:12s}{len(idx):5d}{len(np.unique(labels[idx])):7d}   too few")
            continue
        m = cw_mean(c2, labels, idx)
        l, h = boot(c2, labels, idx, n_boot, rng)
        mn, mb = cw_mean(nn, labels, idx), cw_mean(b0, labels, idx)
        print(f"    {name:12s}{len(idx):5d}{len(np.unique(labels[idx])):7d}{m:8.3f}   [{l:5.3f},{h:5.3f}]{mn:8.3f}{mb:8.3f}{m - mn:+8.3f}")
        out[f"bin_{name}"] = {"n": int(len(idx)), "series": int(len(np.unique(labels[idx]))), "c2": m, "ci": [l, h], "nn": mn, "b0": mb}
        if lo_b == 0.0:
            low_lb = l
    low = "C2 ABOVE CHANCE in the lowest bin" if low_lb > 0.5 else "not established in the lowest bin (lower bound <= 0.5 or too few series)"
    out["lowest_bin"] = low
    print(f"\n== DECLARED READING == pooled rho: {reading};  lowest bin (max similarity < 0.30): {low}")
    print("   (external patents from a few companies; analogues are correlated, handled by the series bootstrap with few series per set)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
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

    sets = {}
    ic = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(ic, "source"), col(ic, "smiles", "bindingdb_smiles", "smiles_std")
    ic = ic[ic[src].isin(PASSED)]
    if "new_positive" in ic.columns:
        ic = ic[ic["new_positive"].str.lower().isin(["true", "1", "yes"])]
    sets["icagen"] = list(ic[ic[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    for n, f in [("s2", "e54_source2_parsed_novel.csv")] + list(FILES.items()):
        if (R / f).exists():
            sets[n] = load(R / f)
        else:
            print(f"SKIPPED set {n}: {f} not found")
    pos, setof = [], []
    for n, lst in sets.items():
        pos += lst
        setof += [n] * len(lst)
    setof = np.array(setof)
    print("Positives per set: " + ", ".join(f"{n} {int((setof == n).sum())}" for n in sets))

    labels, off = np.zeros(len(pos), int), 0
    for n in sets:
        idx = np.where(setof == n)[0]
        lab, _ = butina([pos[i] for i in idx])
        labels[idx] = lab + off
        off += int(lab.max()) + 1

    hts_pos = [s for s in dev.loc[dev["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    hfp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in hts_pos]
    maxsim = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), hfp)) for s in pos])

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
    nnd = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos))])
    own = {}
    for i in np.argsort(-nnd):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:k]
        used[idx] = True
        own[int(i)] = idx
    print(f"Decoy pool {len(pool)}; {k} matched decoys per positive ({k * len(pos)} in total)")

    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b_pos, b_dec = b0m.decision_function(scal.transform(pp)), b0m.decision_function(scal.transform(pm_all))
    pc_, pd_ = compute_features(pos, a.workers)
    mc_, md_ = compute_features(pool, a.workers)
    model = fit(X, y, par)
    c_pos, c_dec = model.predict_proba(matrix(pc_, pd_, keep))[:, 1], model.predict_proba(matrix(mc_, md_, keep))[:, 1]
    n_dec = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), hfp)) for s in pool])

    def per(sp_, sd_):
        return np.array([share(sp_[i], sd_[own[i]]) for i in range(len(pos))])

    c2, bb, nn = per(c_pos, c_dec), per(b_pos, b_dec), per(maxsim, n_dec)
    print(f"\nMatching check: pooled B0 plain AUC {bb.mean():.3f} (must be <= 0.58); pooled plain C2 {c2.mean():.3f}; NN {nn.mean():.3f}")
    if bb.mean() > 0.58 and not a.quick:
        raise SystemExit("Matching inadequate (B0 > 0.58): no verdict. The limit is not moved.")

    out = analyse(setof, labels, maxsim, c2, nn, bb, a.n_boot, rng)

    print("\n(3) chemotype overlap with the HTS positives (descriptive)")
    hts_sc = Counter(generic_scaffold(s) for s in hts_pos)
    rows = []
    for n in sets:
        idx = np.where(setof == n)[0]
        sc_ = [generic_scaffold(pos[i]) for i in idx]
        shared = np.mean([s in hts_sc for s in sc_])
        print(f"    {n:7s} n {len(idx):3d}  median max similarity {np.median(maxsim[idx]):.2f}  share >= 0.40: {np.mean(maxsim[idx] >= 0.40):.2f}  generic scaffold also among HTS positives: {shared:.2f}")
        rows.append({"set": n, "n": len(idx), "median_maxsim": float(np.median(maxsim[idx])), "share_ge_040": float(np.mean(maxsim[idx] >= 0.40)), "scaffold_shared": float(shared)})
        top = Counter(s for s in sc_ if s not in hts_sc).most_common(3)
        for s, c in top:
            ex = next(pos[i] for i in idx if generic_scaffold(pos[i]) == s)
            print(f"        not in HTS: x{c}  {ex}")
    out["overlap"] = rows
    pd.DataFrame({"set": setof, "series": labels, "smiles": pos, "max_sim_hts": maxsim, "c2_share": c2, "nn_share": nn, "b0_share": bb}).to_csv(R / "chemistry_coverage_positives.csv", index=False)
    (R / "chemistry_coverage.json").write_text(json.dumps(out, indent=2, default=float))
    print("\nSaved reports/chemistry_coverage.json and reports/chemistry_coverage_positives.csv")


if __name__ == "__main__":
    main()
