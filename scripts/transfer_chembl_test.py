#!/usr/bin/env python
"""
Step 3 of the quality plan (E33): does adding ChEMBL Kv7 opener data to C2 help? Declared BEFORE any real run (see log E33). Two sides, one verdict.

Variants (all HistGradientBoosting with the frozen C2 parameters from reports/hts_final_candidate.json, same features, same bit filter):
  BASE  plain C2 trained on dev HTS only.
  T     dev HTS + ChEMBL rows: opener_potent as positives, opener_inactive as negatives, plus a 'source' column (0 = HTS, 1 = ChEMBL). At scoring time
        every compound gets source = 0, so the model is asked 'what would the HTS say'.
  CTRL  same as T but the ChEMBL positives are the KCNQ BLOCKERS instead of the openers. It brings the same ChEMBL-source / literature-chemistry
        effect without any opener knowledge; if T does not beat CTRL, a gain over BASE is a source artefact.
Side 1 (G-C, the only usable gold set): the 46 novel potent openers (max Tanimoto < 0.40 to HTS positives, scaffold absent from the HTS) against the
  2,420 property-matched decoys. Positives are split by scaffold into 5 folds; in each fold the held-out positives, and every ChEMBL training row with
  Tanimoto >= 0.60 to any of them, are removed from training. AUC = mean over positives of the share of decoys they outscore.
Side 2 (HTS non-regression): 5-fold scaffold-cluster out-of-fold AUC on the dev HTS, T vs BASE (ChEMBL rows are always in training, HTS held-out fold scored with source 0).
Pre-declared acceptance (all must hold): (a) T - BASE on G-C >= +0.02 with the 95 % cluster-bootstrap CI above 0; (b) T - CTRL on G-C >= +0.02 with the CI above 0;
  (c) T - BASE on dev HTS OOF AUC >= -0.01. Otherwise T is rejected and plain C2 stays the model. The locked HTS rows are never used for evaluation.
Also reported (descriptive): retigabine-like carbamates among the G-C positives.
Usage: python scripts/transfer_chembl_test.py [--workers 4] [--n-boot 2000] [--skip-hts] [--quick]     (about 20-40 min; --quick only for a smoke test)
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from common import DIRS, ensure_directories
from metrics import roc_auc
from stats_utils import paired_ci
from train_hts_models import compute_features

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
SEED, NOVEL_SIM, LEAK_SIM = 2026, 0.40, 0.60
MIN_GAIN, MAX_HTS_LOSS = 0.02, 0.01
CARBAMATE = Chem.MolFromSmarts("c[NH]C(=O)O[CX4]")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def scaffold(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:  # noqa: BLE001
        return None


def fit(X, y, P):
    return HistGradientBoostingClassifier(learning_rate=P["lr"], max_leaf_nodes=P["leaves"], max_iter=P["iters"], min_samples_leaf=20,
                                          class_weight="balanced", random_state=SEED).fit(X, y)


def matrix(counts, desc, keep):
    return np.hstack([counts[:, keep].astype(np.float32), np.where(np.isfinite(desc), desc, np.nan).astype(np.float32)])


def with_src(X, s):
    return np.hstack([X, np.full((len(X), 1), s, np.float32) if np.isscalar(s) else np.asarray(s, np.float32).reshape(-1, 1)])


def percentile_among(pos_scores, decoy_scores):
    ds = np.sort(decoy_scores)
    return (np.searchsorted(ds, pos_scores, "left") + np.searchsorted(ds, pos_scores, "right")) / 2 / len(ds)


def boot_mean_diff(a, b, clusters, n_boot, rng):
    codes, _ = pd.factorize(pd.Series(clusters))
    rows = [np.where(codes == k)[0] for k in range(codes.max() + 1)]
    d = np.asarray(a) - np.asarray(b)
    vals = [d[np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])].mean() for _ in range(n_boot)]
    return float(d.mean()), (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def dev_features(dev, workers):
    cache = DIRS["processed"] / "hts_features_dev.npz"
    if cache.exists():
        z = np.load(cache)
        if len(z["cid"]) == len(dev) and (z["cid"].astype(str) == dev["cid"].astype(str).to_numpy()).all():
            return z["counts"], z["desc"]
    print("Computing dev features (several minutes)...")
    c, d = compute_features(list(dev["smiles_std"]), workers)
    np.savez_compressed(cache, cid=dev["cid"].to_numpy(), counts=c, desc=d)
    return c, d


def fold_rank(scores, folds):
    out = np.zeros(len(scores))
    for f in np.unique(folds):
        i = np.where(folds == f)[0]
        out[i] = rankdata(scores[i]) / len(i)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-hts", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    cand = json.loads((R / "hts_final_candidate.json").read_text())
    if cand["candidate"] != "C2":
        raise SystemExit(f"Final candidate is {cand['candidate']}, this test is defined against plain C2.")
    par = dict(cand["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y_dev = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X_dev = matrix(counts, desc, keep)
    print(f"Dev HTS: {len(dev)} compounds, {int(y_dev.sum())} positives, {len(keep)} bits kept; parameters {par}")

    # ---- ChEMBL benchmark ----
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm["mol"] = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in bm["smiles"]]
    bm = bm[bm["mol"].notna() & bm["class"].isin(["opener_potent", "opener_inactive", "blocker"])].reset_index(drop=True)
    bm["fp"] = [GEN.GetFingerprint(m) for m in bm["mol"]]
    bc, bd = compute_features(list(bm["smiles"]), a.workers)
    X_bm = matrix(bc, bd, keep)
    dcy = pd.read_csv(P / "kv7_decoys.csv")
    scol = "smiles" if "smiles" in dcy else "smiles_std"
    dcy = dcy[[Chem.MolFromSmiles(s) is not None for s in dcy[scol]]].reset_index(drop=True)
    dc, dd = compute_features(list(dcy[scol]), a.workers)
    X_dec = with_src(matrix(dc, dd, keep), 0)

    # ---- G-C definition (same as gold_set_inventory.py) ----
    pos_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    hts_scaf = {scaffold(s) for s in sp["smiles_std"]}
    pot = np.where(bm["class"] == "opener_potent")[0]
    sim = np.array([max(DataStructs.BulkTanimotoSimilarity(bm["fp"][i], pos_fps)) for i in pot])
    new_scaf = np.array([scaffold(bm["smiles"][i]) not in hts_scaf for i in pot])
    novel = pot[(sim < NOVEL_SIM) & new_scaf]
    ncl = np.array([scaffold(bm["smiles"][i]) for i in novel])
    print(f"G-C: {len(novel)} novel potent openers in {len(set(ncl))} scaffold clusters, {len(dcy)} decoys")
    neg_rows = np.where(bm["class"] == "opener_inactive")[0]
    blk_rows = np.where(bm["class"] == "blocker")[0]

    # ---- BASE on G-C ----
    base = fit(X_dev, y_dev, par)
    s_dec_base = base.predict_proba(X_dec[:, :-1])[:, 1]
    s_pos_base = base.predict_proba(X_bm[novel])[:, 1]
    p_base = percentile_among(s_pos_base, s_dec_base)
    print(f"BASE on G-C: AUC {p_base.mean():.3f}  [{(time.time() - t0) / 60:.1f} min]")

    # ---- T and CTRL on G-C, scaffold folds ----
    p_t, p_ctrl = np.zeros(len(novel)), np.zeros(len(novel))
    nsplit = min(5, len(set(ncl)))
    for k, (_, te) in enumerate(GroupKFold(n_splits=nsplit).split(novel, groups=ncl), 1):
        held = novel[te]
        held_fps = [bm["fp"][i] for i in held]

        def allowed(rows):
            return np.array([i for i in rows if i not in set(held) and max(DataStructs.BulkTanimotoSimilarity(bm["fp"][i], held_fps)) < LEAK_SIM], int)

        for name, pos_rows, store in (("T", pot, p_t), ("CTRL", blk_rows, p_ctrl)):
            pr, nr = allowed(pos_rows), allowed(neg_rows)
            Xc = np.vstack([X_bm[pr], X_bm[nr]])
            yc = np.r_[np.ones(len(pr)), np.zeros(len(nr))]
            model = fit(np.vstack([with_src(X_dev, 0), with_src(Xc, 1)]), np.r_[y_dev, yc], par)
            sd = model.predict_proba(X_dec)[:, 1]
            sp_ = model.predict_proba(with_src(X_bm[held], 0))[:, 1]
            store[te] = percentile_among(sp_, sd)
            print(f"  fold {k}/{nsplit} {name}: {len(pr)} ChEMBL positives, {len(nr)} negatives in training  [{(time.time() - t0) / 60:.1f} min]")
    d_tb, ci_tb = boot_mean_diff(p_t, p_base, ncl, a.n_boot, rng)
    d_tc, ci_tc = boot_mean_diff(p_t, p_ctrl, ncl, a.n_boot, rng)
    print(f"\nG-C AUC: BASE {p_base.mean():.3f}, T {p_t.mean():.3f}, CTRL {p_ctrl.mean():.3f}")
    print(f"  T - BASE {d_tb:+.3f} [{ci_tb[0]:+.3f}, {ci_tb[1]:+.3f}]   T - CTRL {d_tc:+.3f} [{ci_tc[0]:+.3f}, {ci_tc[1]:+.3f}]")
    carb = np.array([bm["mol"][i].HasSubstructMatch(CARBAMATE) for i in novel])
    if carb.any():
        print(f"  retigabine-like aryl carbamates among G-C positives: {int(carb.sum())}; mean percentile BASE {p_base[carb].mean():.2f}, T {p_t[carb].mean():.2f}, CTRL {p_ctrl[carb].mean():.2f}")
    else:
        print("  no retigabine-like aryl carbamate among the G-C positives (they are in the HTS-similar part of the benchmark).")
    pd.DataFrame({"smiles": bm["smiles"][novel].to_numpy(), "cluster": ncl, "pct_base": p_base, "pct_T": p_t, "pct_ctrl": p_ctrl}).to_csv(R / "transfer_gc_positives.csv", index=False)

    # ---- HTS non-regression ----
    hts_diff, hts_ci = None, None
    if not a.skip_hts:
        pr, nr = pot, neg_rows
        Xc = np.vstack([X_bm[pr], X_bm[nr]])
        yc = np.r_[np.ones(len(pr)), np.zeros(len(nr))]
        folds = np.zeros(len(dev), int)
        for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_dev, y_dev, dev["cluster"]), 1):
            folds[te] = f
        s_b, s_t = np.zeros(len(dev)), np.zeros(len(dev))
        for f in range(1, 6):
            te, tr = folds == f, folds != f
            s_b[te] = fit(X_dev[tr], y_dev[tr], par).predict_proba(X_dev[te])[:, 1]
            s_t[te] = fit(np.vstack([with_src(X_dev[tr], 0), with_src(Xc, 1)]), np.r_[y_dev[tr], yc], par).predict_proba(with_src(X_dev[te], 0))[:, 1]
            print(f"  HTS fold {f}/5 done  [{(time.time() - t0) / 60:.1f} min]")
        rb, rt = fold_rank(s_b, folds), fold_rank(s_t, folds)
        hts_diff, hts_ci = paired_ci(y_dev, rt, rb, dev["cluster"].to_numpy(), min(a.n_boot, 500), rng)
        print(f"\nDev HTS OOF pooled-rank AUC: BASE {roc_auc(y_dev, rb):.3f}, T {roc_auc(y_dev, rt):.3f}; T - BASE {hts_diff:+.3f} [{hts_ci[0]:+.3f}, {hts_ci[1]:+.3f}]")

    a_ok = d_tb >= MIN_GAIN and ci_tb[0] > 0
    b_ok = d_tc >= MIN_GAIN and ci_tc[0] > 0
    c_ok = None if hts_diff is None else hts_diff >= -MAX_HTS_LOSS
    print("\n== PRE-DECLARED VERDICT ==")
    print(f"(a) T beats BASE on G-C by >= {MIN_GAIN} with CI above 0: {'YES' if a_ok else 'NO'}")
    print(f"(b) T beats CTRL on G-C by >= {MIN_GAIN} with CI above 0: {'YES' if b_ok else 'NO'}")
    print(f"(c) T not worse than BASE on dev HTS by more than {MAX_HTS_LOSS}: {'not run' if c_ok is None else ('YES' if c_ok else 'NO')}")
    verdict = "ACCEPT T as a new candidate (still no wet-lab validation)" if (a_ok and b_ok and c_ok) else "REJECT T: plain C2 stays the model"
    if c_ok is None:
        verdict = "INCOMPLETE (HTS side skipped)"
    print("VERDICT:", verdict)
    (R / "transfer_test.json").write_text(json.dumps({"gc_auc": {"base": float(p_base.mean()), "T": float(p_t.mean()), "ctrl": float(p_ctrl.mean())},
        "T_minus_base": [d_tb, *ci_tb], "T_minus_ctrl": [d_tc, *ci_tc], "hts_T_minus_base": None if hts_diff is None else [hts_diff, *hts_ci],
        "verdict": verdict, "quick": a.quick}, indent=2))
    print("Saved reports/transfer_test.json and reports/transfer_gc_positives.csv")


if __name__ == "__main__":
    main()
