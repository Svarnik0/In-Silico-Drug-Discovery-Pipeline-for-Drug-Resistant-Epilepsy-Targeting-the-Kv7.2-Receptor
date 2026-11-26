#!/usr/bin/env python
"""
SINGLE-USE locked test of the frozen HTS candidate (docs/hts_model_plan.md, gates P.1-P.5). Run once, after the candidate is frozen in
docs/experiment_log.md.

  * Verifies that data/processed/hts_split.csv has the sha256 recorded in the log (E14) before touching any locked row.
  * Trains the candidate named in reports/hts_final_candidate.json on ALL dev rows with the dev-selected hyperparameters; no tuning.
  * Scores the locked rows once. Baselines for context: NN (max Tanimoto to dev positives), D15 (15 descriptors, retrained), and A_full
    (similarity to the ChEMBL potent actives).
Gates (fixed in the plan):
  P.1 AUC CI lower bound > 0.5 on all locked positives AND on the novel stratum (max Tanimoto to dev positives < 0.3)
  P.2 beats nearest-neighbour similarity: paired AUC difference CI lower bound > 0
  P.3 prevalence-reweighted average precision >= 3 x prevalence
  P.4 AUC without PAINS-flagged compounds within 0.03 of the full AUC
  P.5 label-shuffled training gives a locked AUC whose CI includes 0.5
Intervals: bootstrap over clusters. Usage: python scripts/locked_hts_test.py --confirm-single-use
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import warnings

import numpy as np
import pandas as pd
from rdkit import DataStructs, RDLogger
from sklearn.metrics import average_precision_score

from chem_utils import FROZEN_DESCRIPTORS, descriptor_table
from common import DIRS, ensure_directories, sha256_file
from metrics import roc_auc
from stats_utils import auc_ci, paired_ci, weighted_ef
from train_hts_models import Models, bit_fps, compute_extra, compute_features, variant_blocks

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
SEED = 2026
FROZEN_SPLIT_SHA = "1a11f967d787746f80a3abfca2d7ead921cd189b2192330cfe879da7404752e6"


def metrics_row(y, s, w, clusters, n_boot, rng):
    auc, ci, _ = auc_ci(y, s, clusters, n_boot, rng)
    return {"auc": auc, "ci95": ci, "ap_weighted": float(average_precision_score(y, s, sample_weight=w)),
            "ef1_weighted": weighted_ef(y, s, w, 0.01), "ef5_weighted": weighted_ef(y, s, w, 0.05)}


def run_p5_diagnostic(models, base, params, tr, te, y_all, y_te, clusters, kind, args, R):
    """POST HOC. Gate P.5 compares ONE shuffled model's cluster-bootstrap interval with 0.5, which only reflects test-set sampling, not the
    randomness of the shuffle. Here N different shuffles are trained (labels permuted over all dev rows) and scored on the locked rows."""
    n = args.p5_diagnostic
    print(f"\nPOST HOC P.5 diagnostic: {n} label-shuffled {kind} models (seeds 1..{n}); the recorded P.5 verdict is NOT changed.")
    rows = []
    for seed in range(1, n + 1):
        rng = np.random.default_rng(1000 + seed)
        y_shuf = y_all.copy()
        y_shuf[tr] = rng.permutation(y_all[tr])
        sc = models.predict(base, params, tr, te, y_shuf, None)
        auc, ci, _ = auc_ci(y_te, sc, clusters, 200, rng)
        rows.append({"seed": seed, "auc": float(auc), "ci_low": float(ci[0]), "ci_high": float(ci[1])})
        print(f"  seed {seed:2d}: AUC {auc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  (interval includes 0.5: {ci[0] <= 0.5 <= ci[1]})")
    a = np.array([r["auc"] for r in rows])
    se = a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan")
    summary = {"n_seeds": n, "mean_auc": float(a.mean()), "sd_auc": float(a.std(ddof=1)) if len(a) > 1 else None, "min_auc": float(a.min()), "max_auc": float(a.max()),
               "mean_minus_0.5": float(a.mean() - 0.5), "se_of_mean": float(se),
               "seeds_with_interval_including_0.5": int(sum(r["ci_low"] <= 0.5 <= r["ci_high"] for r in rows)),
               "original_single_seed_result": "AUC 0.571 [0.529, 0.612] (P.5 FAIL, recorded)",
               "post_hoc_P5b_mean_within_0.03_of_0.5": bool(abs(a.mean() - 0.5) <= 0.03)}
    print(f"\n  mean AUC {summary['mean_auc']:.3f}, sd {summary['sd_auc']:.3f}, range [{summary['min_auc']:.3f}, {summary['max_auc']:.3f}]; "
          f"{summary['seeds_with_interval_including_0.5']} of {n} seeds have an interval that includes 0.5")
    print(f"  Post hoc P.5b (mean shuffled AUC within 0.03 of 0.5): {'PASS' if summary['post_hoc_P5b_mean_within_0.03_of_0.5'] else 'FAIL'}")
    print("  Reading: a mean near 0.5 with a spread that covers 0.571 means the original FAIL was one seed (gate design flaw). A mean clearly above 0.5 means "
          "the shuffled models keep real signal (check for leakage or a label-free trend).")
    print("  The recorded P.5 verdict stays FAIL. Log this as post hoc.")
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    (R / "hts_p5_diagnostic.json").write_text(json.dumps({"when": stamp, "candidate": kind, "post_hoc": True, "summary": summary, "seeds": rows}, indent=2), encoding="utf-8")
    with open(R / "test_fold_access.log", "a", encoding="utf-8") as log:
        log.write(f"{stamp} HTS locked rows locked_hts_test.py POST HOC P.5 diagnostic ({n} seeds), candidate {kind}\n")
    print("Saved reports/hts_p5_diagnostic.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm-single-use", action="store_true")
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--expect-split-sha", default=FROZEN_SPLIT_SHA)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--p5-diagnostic", type=int, default=0, metavar="N",
                    help="POST HOC diagnostic of gate P.5: train N label-shuffled models (different seeds) and score the locked rows. Needs the locked test to "
                         "have been run already; never touches the results, the marker or the gate verdicts.")
    args = ap.parse_args()
    if not args.confirm_single_use and not args.p5_diagnostic:
        print(__doc__)
        raise SystemExit("\nNothing was run. Add --confirm-single-use to test the frozen candidate on the locked rows.")
    ensure_directories()
    R = DIRS["reports"]
    marker = R / "hts_locked_done.json"
    if args.p5_diagnostic and not marker.exists():
        raise SystemExit("The P.5 diagnostic is post hoc and only makes sense after the single locked test has been run (no marker found).")
    if marker.exists() and not args.force_rerun and not args.p5_diagnostic:
        raise SystemExit(f"The locked HTS test was already run ({json.loads(marker.read_text())['when']}). Use --force-rerun only for a logged post-hoc rerun.")
    split_path = DIRS["processed"] / "hts_split.csv"
    if sha256_file(split_path) != args.expect_split_sha:
        raise SystemExit("hts_split.csv does not match the frozen sha256 in the log. Refusing to read any locked row.")
    cand = json.loads((R / "hts_final_candidate.json").read_text())
    kind, params = cand["candidate"], dict(cand["params"])
    base = params.pop("base", kind)
    print(f"Frozen candidate: {kind} (model family {base}), parameters {params}, ChEMBL actives added: {cand['uses_chembl']}")
    rng = np.random.default_rng(SEED)

    table = pd.read_csv(split_path)
    dev = table[table["split"] == "dev"].reset_index(drop=True)
    lock = table[table["split"] == "locked"].reset_index(drop=True)
    print(f"Training rows (dev): {len(dev)} ({int(dev.label.sum())} positives); locked rows: {len(lock)} ({int(lock.label.sum())} positives)")

    def feats(frame, name):
        cache = DIRS["processed"] / f"hts_features_{name}.npz"
        if cache.exists() and (np.load(cache, allow_pickle=True)["cid"] == frame["cid"].to_numpy()).all():
            z = np.load(cache, allow_pickle=True)
            return z["counts"], z["desc"]
        print(f"Computing {name} features...")
        c, d = compute_features(list(frame["smiles_std"]), args.workers)
        np.savez_compressed(cache, cid=frame["cid"].to_numpy(), counts=c, desc=d)
        return c, d

    c_dev, d_dev = feats(dev, "dev")
    c_lock, d_lock = feats(lock, "locked")
    counts, desc = np.vstack([c_dev, c_lock]), np.vstack([d_dev, d_lock])
    desc = np.where(np.isfinite(desc), desc, np.nan)
    allf = pd.concat([dev, lock], ignore_index=True)
    n_dev = len(dev)
    keep = np.where((c_dev > 0).sum(axis=0) >= 10)[0]  # decided on dev rows only
    d15 = descriptor_table(allf["smiles_std"], False)[FROZEN_DESCRIPTORS].fillna(0).to_numpy()
    models = Models(counts, desc, d15, keep)
    if base in ("V1", "V2"):
        def xfeats(frame, name):
            cache = DIRS["processed"] / f"hts_features_{name}_extra.npz"
            if cache.exists() and (np.load(cache, allow_pickle=True)["cid"] == frame["cid"].to_numpy()).all():
                z = np.load(cache, allow_pickle=True)
                return z["ap"], z["mac"], z["ph"]
            print(f"Computing {name} variant features...")
            a, m_, p_ = compute_extra(list(frame["smiles_std"]), args.workers)
            np.savez_compressed(cache, cid=frame["cid"].to_numpy(), ap=a, mac=m_, ph=p_)
            return a, m_, p_
        a1, m1, p1 = xfeats(dev, "dev")
        a2, m2, p2 = xfeats(lock, "locked")
        blocks, _ = variant_blocks(np.vstack([a1, a2]), np.vstack([m1, m2]), np.concatenate([p1, p2]), n_dev)  # bit choice from dev rows only
        models.add_variants(blocks)
    y_all = allf["label"].to_numpy()
    tr, te = np.arange(n_dev), np.arange(n_dev, len(allf))

    extra = None
    if cand["uses_chembl"]:
        bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
        ch_smiles = list(bench.loc[bench["class"] == "opener_potent", "smiles"])
        cc, cd = compute_features(ch_smiles, 1)
        cd = np.where(np.isfinite(cd), cd, np.nan)
        extra = (np.log1p(cc[:, keep].astype(np.float32)), np.hstack([cc[:, keep].astype(np.float32), cd]), np.ones(len(ch_smiles), dtype=int))

    # ---------- scores on the locked rows (candidate, shuffled control, baselines)
    y_te = lock["label"].to_numpy()
    if args.p5_diagnostic:
        run_p5_diagnostic(models, base, params, tr, te, y_all, y_te, lock["cluster"].to_numpy(), kind, args, R)
        return
    scores = {kind: models.predict(base, params, tr, te, y_all, extra), "D15": models.predict("D15", {}, tr, te, y_all)}
    y_shuf = y_all.copy()
    y_shuf[tr] = rng.permutation(y_all[tr])
    scores["shuffled"] = models.predict(base, params, tr, te, y_shuf, None)
    fps_all = bit_fps(allf["smiles_std"])
    dev_pos = [fps_all[i] for i in tr if y_all[i] == 1]
    nn = np.array([max(DataStructs.BulkTanimotoSimilarity(fps_all[i], dev_pos)) for i in te])
    scores["NN"] = nn
    scores["A_full"] = lock["maxsim_chembl_potent"].to_numpy()

    w = np.where(y_te == 1, 1.0, lock["weight"].to_numpy())
    clusters = lock["cluster"].to_numpy()
    prevalence = float(y_te.sum() / w.sum())
    novel_pos = (y_te == 1) & (nn < 0.3)
    novel_mask = novel_pos | (y_te == 0)
    print(f"Locked prevalence (reweighted): {prevalence:.3%}; novel-stratum positives: {int(novel_pos.sum())}; analog-stratum positives: {int((y_te == 1).sum() - novel_pos.sum())}")

    results = {"candidate": kind, "params": cand["params"], "prevalence": prevalence, "models": {}, "strata": {}, "paired": {}}
    for name in (kind, "NN", "D15", "A_full", "shuffled"):
        results["models"][name] = metrics_row(y_te, scores[name], w, clusters, args.n_boot, rng)
    results["strata"]["novel"] = metrics_row(y_te[novel_mask], scores[kind][novel_mask], w[novel_mask], clusters[novel_mask], args.n_boot, rng)
    analog_mask = (y_te == 0) | ((y_te == 1) & ~novel_pos)
    results["strata"]["analog"] = metrics_row(y_te[analog_mask], scores[kind][analog_mask], w[analog_mask], clusters[analog_mask], args.n_boot, rng)
    for other in ("NN", "D15", "A_full"):
        d, ci = paired_ci(y_te, scores[kind], scores[other], clusters, args.n_boot, rng)
        results["paired"][f"{kind} minus {other}"] = {"diff": d, "ci95": ci}
    no_pains = lock["pains"].to_numpy() == 0
    results["no_pains_auc"] = roc_auc(y_te[no_pains], scores[kind][no_pains])
    w236 = lock["conf_2558"].to_numpy()
    results["w236"] = {}
    for label in ("inactive", "active"):
        m = (y_te == 0) | (w236 == label)
        if (y_te[m] == 1).sum() >= 10:
            results["w236"][label] = {"n_pos": int((y_te[m] == 1).sum()), "auc": roc_auc(y_te[m], scores[kind][m])}

    # ---------- print
    print("\n=== LOCKED TEST (317-ish positives; clusters bootstrapped) ===")
    for name, m in results["models"].items():
        print(f"  {name:9s} AUC {m['auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]  AP(reweighted) {m['ap_weighted']:.4f}  EF1% {m['ef1_weighted']:.1f}  EF5% {m['ef5_weighted']:.1f}")
    for k, v in results["strata"].items():
        print(f"  {kind} on the {k} stratum: AUC {v['auc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]  AP {v['ap_weighted']:.4f}")
    for k, v in results["paired"].items():
        print(f"  {k}: {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print(f"  AUC without PAINS-flagged compounds: {results['no_pains_auc']:.3f}")
    for k, v in results["w236"].items():
        print(f"  positives {k} on W236L (n={v['n_pos']}): AUC {v['auc']:.3f}")

    m, nov = results["models"][kind], results["strata"]["novel"]
    sh = results["models"]["shuffled"]
    gates = {"P.1 AUC CI lower > 0.5 on all locked positives AND on the novel stratum": bool(m["ci95"][0] > 0.5 and nov["ci95"][0] > 0.5),
             "P.2 beats nearest-neighbour similarity (paired CI lower > 0)": bool(results["paired"][f"{kind} minus NN"]["ci95"][0] > 0),
             "P.3 reweighted AP >= 3 x prevalence": bool(m["ap_weighted"] >= 3 * prevalence),
             "P.4 AUC without PAINS within 0.03 of the full AUC": bool(abs(results["no_pains_auc"] - m["auc"]) <= 0.03),
             "P.5 shuffled-label control includes 0.5": bool(sh["ci95"][0] <= 0.5 <= sh["ci95"][1])}
    print("\n=== PRE-DECLARED GATES ===")
    for k, v in gates.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    results["gates"] = gates
    print("\nThis was the single locked test. Do not refit or tune on these rows; any further modelling is post hoc and must be labelled so.")

    stamp = dt.datetime.now().isoformat(timespec="seconds")
    marker.write_text(json.dumps({"when": stamp, "forced_rerun": bool(args.force_rerun), "candidate": kind}, indent=2))
    with open(R / "test_fold_access.log", "a", encoding="utf-8") as log:
        log.write(f"{stamp} HTS locked rows locked_hts_test.py candidate {kind} {' '.join(sys.argv)}\n")
    (R / "hts_locked_results.json").write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    lock.assign(**{f"score_{k}": v for k, v in scores.items()}).drop(columns=["smiles_std"]).to_csv(R / "hts_locked_scores.csv", index=False)
    print("Saved reports/hts_locked_results.json and reports/hts_locked_scores.csv")


if __name__ == "__main__":
    main()