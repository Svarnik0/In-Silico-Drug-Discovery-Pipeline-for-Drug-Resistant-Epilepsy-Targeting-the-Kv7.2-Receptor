#!/usr/bin/env python
"""
HTS validation (docs/experiment_log.md, "FROZEN HTS plan" and its amendment). Run ONCE after download_pubchem_hts.py --download.

Candidates (no others): A_full (max Tanimoto to all ChEMBL potent actives), M2_dev (15 descriptors, logistic regression C=1, trained
on dev folds 3+4 as in the locked test), M2_all (same model trained on all five folds). Positives: T2 = active in AID 2239 and AID 2287
(fallback T1 = active in AID 2239 if T2 < --min-positives). Negatives: sampled AID 2239 inactives, reweighted to the true prevalence for
average precision and enrichment. Compounds already in the ChEMBL benchmark are removed (InChIKey connectivity block).
Intervals: bootstrap over clusters (Butina on the positives; every negative is its own cluster).

Verdicts (pre-declared, gates H.2 and H.3):
  H.2 descriptor signal is real  : M2_all AUC > 0.55 and its CI lower bound > 0.5 on T2 vs HTS inactives
      library style              : M2_dev separates ChEMBL actives (folds 0-2, not trained on) from HTS inactives (CI lower > 0.5)
                                   but M2_all does NOT pass H.2
  H.3 M2_all beats A_full        : paired AUC difference CI lower bound > 0 AND prevalence-reweighted average precision higher
Usage: python scripts/evaluate_hts.py
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from sklearn.metrics import average_precision_score

from chem_utils import FROZEN_DESCRIPTORS, descriptor_table, load_table, standardize
from common import DIRS, ensure_directories
from metrics import roc_auc
from stats_utils import auc_ci, make_model, paired_ci, weighted_ef

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
SEED = 2026


def clusters_for(fps, y, cutoff=0.6):
    """Butina clusters for positives; every negative is its own cluster."""
    pos = np.where(y == 1)[0]
    dist = []
    for i in range(1, len(pos)):
        dist.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[pos[i]], [fps[j] for j in pos[:i]])))
    labels = np.array([f"n{i}" for i in range(len(y))], dtype=object)
    for c, members in enumerate(Butina.ClusterData(dist, len(pos), cutoff, isDistData=True)):
        for m in members:
            labels[pos[m]] = f"p{c}"
    return labels


def evaluate(name, y, scores, w, clusters, n_boot, rng):
    out = {}
    for model, s in scores.items():
        auc, ci, _ = auc_ci(y, s, clusters, n_boot, rng)
        out[model] = {"auc": auc, "ci95": ci, "ap_weighted": float(average_precision_score(y, s, sample_weight=w)),
                      "ef1_weighted": weighted_ef(y, s, w, 0.01), "ef5_weighted": weighted_ef(y, s, w, 0.05)}
    paired = {}
    for a, b in (("M2_all", "A_full"), ("M2_dev", "A_full"), ("M2_all", "M2_dev")):
        d, ci = paired_ci(y, scores[a], scores[b], clusters, n_boot, rng)
        paired[f"{a} minus {b}"] = {"diff": d, "ci95": ci}
    print(f"\n--- {name}: positives {int(y.sum())}, negatives {int((y == 0).sum())} ---")
    for model, m in out.items():
        print(f"  {model:7s} AUC {m['auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]  AP(reweighted) {m['ap_weighted']:.4f}  EF1% {m['ef1_weighted']:.1f}  EF5% {m['ef5_weighted']:.1f}")
    for k, v in paired.items():
        print(f"  {k}: {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    return {"models": out, "paired": paired, "n_pos": int(y.sum()), "n_neg": int((y == 0).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--min-positives", type=int, default=30)
    ap.add_argument("--near-dup", type=float, default=0.7)
    args = ap.parse_args()
    ensure_directories()
    rng = np.random.default_rng(SEED)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # ---------------- HTS compounds
    hts = pd.read_csv(DIRS["processed"] / "pubchem_hts_compounds.csv")
    mols = [standardize(s) for s in hts["smiles"]]
    keep = [m is not None for m in mols]
    hts, mols = hts[keep].reset_index(drop=True), [m for m in mols if m is not None]
    hts["smiles_std"] = [Chem.MolToSmiles(m) for m in mols]
    hts["block"] = [Chem.MolToInchiKey(m).split("-")[0] for m in mols]
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    bench_blocks = {Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split("-")[0] for s in bench["smiles"] if isinstance(s, str) and Chem.MolFromSmiles(s)}
    overlap = hts["block"].isin(bench_blocks)
    print(f"HTS compounds read: {len(hts)}; standardisation failures dropped: {sum(not k for k in keep)}; already in the ChEMBL benchmark (dropped): {int(overlap.sum())}")
    hts = hts[~overlap].copy()
    hts["is_act"] = hts["primary"].eq("active")
    hts = hts.sort_values("is_act", ascending=False).drop_duplicates("block").reset_index(drop=True)  # keep the active record of a duplicate structure

    t2 = hts["is_act"] & hts["conf_2287"].eq("active")
    set_aside = (~hts["is_act"]) & hts["conf_2287"].eq("active")  # inactive in the primary screen but active on retest: not a clean negative
    negatives = (~hts["is_act"]) & ~set_aside
    tier, pos_mask = ("T2", t2) if t2.sum() >= args.min_positives else ("T1", hts["is_act"])
    print(f"Positives {tier}: {int(pos_mask.sum())}; negatives: {int(negatives.sum())}; set aside (primary-inactive but confirmed): {int(set_aside.sum())}; "
          f"primary actives failing confirmation: {int((hts.is_act & hts.conf_2287.eq('inactive')).sum())}; not retested: {int((hts.is_act & hts.conf_2287.eq('untested')).sum())}")

    # ---------------- models (trained on ChEMBL benchmark only)
    tab = load_table(argparse.Namespace(folds=[0, 1, 2, 3, 4], decoys_tag="_uncapped"))
    tab = pd.concat([tab, descriptor_table(tab["smiles"], False)], axis=1)
    train_pool = tab[tab.group.isin(["active", "decoy"])]
    models = {}
    for name, folds in (("M2_dev", [3, 4]), ("M2_all", [0, 1, 2, 3, 4])):
        t = train_pool[train_pool.fold.isin(folds)].dropna(subset=FROZEN_DESCRIPTORS)
        models[name] = make_model().fit(t[FROZEN_DESCRIPTORS], t["label"])
    actives_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in bench.loc[bench["class"] == "opener_potent", "smiles"]]

    use = hts[pos_mask | negatives].reset_index(drop=True)
    desc = descriptor_table(use["smiles_std"], False)
    ok = desc[FROZEN_DESCRIPTORS].notna().all(axis=1).to_numpy()
    use, desc = use[ok].reset_index(drop=True), desc[ok].reset_index(drop=True)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in use["smiles_std"]]
    use["maxsim"] = [max(DataStructs.BulkTanimotoSimilarity(f, actives_fps)) for f in fps]
    scores = {"A_full": use["maxsim"].to_numpy(), **{n: m.predict_proba(desc[FROZEN_DESCRIPTORS])[:, 1] for n, m in models.items()}}
    pos_flag = (pos_mask.loc[hts[pos_mask | negatives].index].to_numpy())[ok]
    y = pos_flag.astype(int)
    w = np.where(y == 1, 1.0, use["weight"].to_numpy())
    clusters = clusters_for(fps, y)
    print(f"Evaluable compounds (descriptors computed): {len(use)}; median max-similarity to ChEMBL potent actives: positives {np.median(use.maxsim[y == 1]):.3f}, negatives {np.median(use.maxsim[y == 0]):.3f}")

    results = {"tier": tier}
    results["main"] = evaluate(f"MAIN: {tier} vs HTS inactives", y, scores, w, clusters, args.n_boot, rng)

    # ---------------- variants (descriptive)
    far = (use["maxsim"] < args.near_dup).to_numpy()
    if far[y == 1].sum() >= 20:
        sub = np.where(far)[0]
        results["no_near_duplicates"] = evaluate(f"VARIANT: compounds with max similarity >= {args.near_dup} to a ChEMBL potent active removed",
                                                 y[sub], {k: v[sub] for k, v in scores.items()}, w[sub], clusters[sub], args.n_boot, rng)
    if "conf_2558" in use.columns:
        print("\n--- DESCRIPTIVE: positives split by the W236L mutant patch-clamp assay (AID 2558) ---")
        for label, mask in (("W236L-active (not retigabine-pocket dependent)", use["conf_2558"].eq("active")),
                            ("W236L-inactive", use["conf_2558"].eq("inactive")), ("not tested in AID 2558", use["conf_2558"].eq("untested"))):
            sel = np.where(((y == 1) & mask.to_numpy()) | (y == 0))[0]
            n = int(((y == 1) & mask.to_numpy()).sum())
            if n >= 10:
                print(f"  {label} (n={n}): " + ", ".join(f"{k} {roc_auc(y[sel], v[sel]):.3f}" for k, v in scores.items()))
            else:
                print(f"  {label}: n={n}, too few")

    # ---------------- library-style test (decisive)
    print("\n--- LIBRARY-STYLE TEST: does M2 separate ChEMBL compounds from HTS inactives? ---")
    neg_idx = np.where(y == 0)[0]
    chembl = tab[tab.fold.isin([0, 1, 2]) & tab.group.isin(["active", "decoy"])].copy()
    chembl_desc = descriptor_table(chembl["smiles"], False)
    chembl_score = models["M2_dev"].predict_proba(chembl_desc[FROZEN_DESCRIPTORS].fillna(chembl_desc[FROZEN_DESCRIPTORS].median()))[:, 1]
    library = {}
    for label, grp in (("ChEMBL actives (folds 0-2, not trained on)", "active"), ("ZINC decoys (folds 0-2)", "decoy")):
        m = (chembl.group == grp).to_numpy()
        yy = np.r_[np.ones(m.sum()), np.zeros(len(neg_idx))].astype(int)
        ss = np.r_[chembl_score[m], scores["M2_dev"][neg_idx]]
        cc = np.r_[chembl.loc[m, "cluster"].to_numpy().astype(object), clusters[neg_idx]]
        auc, ci, _ = auc_ci(yy, ss, cc, args.n_boot, rng)
        library[label] = {"auc": auc, "ci95": ci}
        print(f"  M2_dev AUC, {label} vs HTS inactives: {auc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
    results["library_test"] = library

    # ---------------- verdicts
    main = results["main"]
    m2 = main["models"]["M2_all"]
    h2 = bool(m2["auc"] > 0.55 and m2["ci95"][0] > 0.5)
    lib_sep = library["ChEMBL actives (folds 0-2, not trained on)"]["ci95"][0] > 0.5
    pr = main["paired"]["M2_all minus A_full"]
    h3 = bool(pr["ci95"][0] > 0 and m2["ap_weighted"] > main["models"]["A_full"]["ap_weighted"])
    verdicts = {"H.2 descriptor signal is real on HTS (M2_all AUC > 0.55 and CI lower > 0.5)": h2,
                "library style (M2_dev separates ChEMBL actives from MLSMR but M2_all fails H.2)": bool(lib_sep and not h2),
                "H.3 M2_all beats A_full (paired CI lower > 0 and higher reweighted AP)": h3}
    print("\n=== PRE-DECLARED VERDICTS ===")
    for k, v in verdicts.items():
        print(f"  {k}: {'YES' if v else 'NO'}")
    print("\nCaveats: HTS hits include assay artefacts; T2 is biased to strong primary hits; MLSMR differs from ChEMBL (the point of this test). "
          "This evaluation is done once; further modelling is post hoc.")
    results["verdicts"] = verdicts
    (DIRS["reports"] / "hts_evaluation.json").write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    use.assign(label=y, **{f"score_{k}": v for k, v in scores.items()}).to_csv(DIRS["reports"] / "hts_scores.csv", index=False)
    print("Saved reports/hts_evaluation.json and reports/hts_scores.csv")


if __name__ == "__main__":
    main()
