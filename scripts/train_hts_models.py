#!/usr/bin/env python
"""
Dev-fold development of the HTS models (docs/hts_model_plan.md section 5, experiment_log E14). Uses ONLY rows with split == 'dev'.
Locked rows are never read for labels or features. Nothing here is the final test.

Evaluation: leave-one-dev-fold-out (train on 4 grouped dev folds, predict the 5th), five times.
Baselines  NN (max Tanimoto to the training positives), D15 (logistic regression on the 15 frozen descriptors).
Candidates C1 logistic regression on log1p Morgan counts (C in {0.01, 0.1, 1}); C2 gradient boosting on Morgan counts + RDKit 2D descriptors
           (4 settings); C3 = the better of C1/C2 plus the ChEMBL potent actives as extra training positives.
Selection  (declared in E14): hyperparameters by mean per-fold AUC; C3's base model and the FINAL candidate by pooled out-of-fold AUC on the
           dev novel stratum (positives with max Tanimoto to the training positives < 0.3); ties within 0.01 -> higher reweighted average
           precision, then the simpler model. The choice is written to reports/hts_final_candidate.json.
Variants (only with --variants; declared in E16 before use, max two, no extra tuning): V1 = C2 + hashed atom-pair counts + MACCS keys;
           V2 = C2 + Gobbi 2D pharmacophore bits (RDKit Pharm2D). Both reuse the best C2 hyperparameters and enter the same selection rule.
           Unsupervised feature filters use dev bit frequency only: atom-pair bits in >= 10 compounds, pharmacophore bits in >= 20 (top 2000).
Also run on the final candidate: a label-shuffled control (gate P.5 preview) and an AUC with PAINS-flagged compounds removed (P.4 preview).
Usage: python scripts/train_hts_models.py                 (add --quick for a fast smoke test)
       python scripts/train_hts_models.py --variants      (also fits V1 and V2; rewrites hts_final_candidate.json with the same rule)
Descriptor features take several minutes the first time and are cached in data/processed/hts_features_dev.npz.
"""
from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Pharm2D import Gobbi_Pharm2D, Generate
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chem_utils import FROZEN_DESCRIPTORS, descriptor_table
from common import DIRS, ensure_directories
from metrics import roc_auc
from stats_utils import paired_ci, weighted_ef

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
SEED = 2026
NOVEL_SIM = 0.3
DESC_NAMES = [n for n, _ in Descriptors._descList]


def _chunk_features(smiles_list):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    counts, desc = [], []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        counts.append(gen.GetCountFingerprintAsNumPy(m).astype(np.int16))
        try:
            d = Descriptors.CalcMolDescriptors(m)
            row = np.array([d.get(n, np.nan) for n in DESC_NAMES], dtype=np.float64)
        except Exception:  # noqa: BLE001
            row = np.full(len(DESC_NAMES), np.nan)
        row[~np.isfinite(row)] = np.nan
        row[np.abs(row) > 1e6] = np.nan
        desc.append(row.astype(np.float32))
    return np.array(counts), np.array(desc)


def compute_features(smiles, workers):
    chunks = [smiles[i:i + 500] for i in range(0, len(smiles), 500)]
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_chunk_features, chunks))
    else:
        parts = [_chunk_features(c) for c in chunks]
    return np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts])


def _chunk_extra(smiles_list):
    gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    ap, mac, ph = [], [], []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        ap.append(gen.GetCountFingerprintAsNumPy(m).astype(np.int16))
        mac.append(np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.uint8))
        try:
            ph.append(np.array(sorted(Generate.Gen2DFingerprint(m, Gobbi_Pharm2D.factory).GetOnBits()), dtype=np.int32))
        except Exception:  # noqa: BLE001
            ph.append(np.array([], dtype=np.int32))
    return np.array(ap), np.array(mac), ph


def compute_extra(smiles, workers):
    """Atom-pair counts, MACCS keys and Gobbi Pharm2D on-bit lists (variants V1 and V2)."""
    chunks = [smiles[i:i + 500] for i in range(0, len(smiles), 500)]
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_chunk_extra, chunks))
    else:
        parts = [_chunk_extra(c) for c in chunks]
    ph = np.empty(sum(len(p[2]) for p in parts), dtype=object)
    k = 0
    for p in parts:
        for item in p[2]:
            ph[k] = item
            k += 1
    return np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts]), ph


def pharm_dense(ph_lists, bits):
    index = {b: i for i, b in enumerate(bits)}
    out = np.zeros((len(ph_lists), len(bits)), dtype=np.uint8)
    for r, arr in enumerate(ph_lists):
        for b in arr:
            j = index.get(int(b))
            if j is not None:
                out[r, j] = 1
    return out


def variant_blocks(ap, mac, ph, dev_n, min_ap=10, min_ph=20, cap_ph=2000):
    """Feature blocks for V1/V2. Bit selection uses the first dev_n rows (dev) only and no labels."""
    keep_ap = np.where((ap[:dev_n] > 0).sum(axis=0) >= min_ap)[0]
    freq = pd.Series(np.concatenate([a for a in ph[:dev_n]]) if dev_n else []).value_counts()
    bits = sorted(freq[freq >= min_ph].index[:cap_ph].astype(int).tolist())
    v1 = np.hstack([ap[:, keep_ap].astype(np.float32), mac.astype(np.float32)])
    v2 = pharm_dense(ph, bits).astype(np.float32)
    return {"V1": v1, "V2": v2}, {"atom_pair_bits": int(len(keep_ap)), "maccs": int(mac.shape[1]), "pharm2d_bits": int(len(bits))}


def bit_fps(smiles):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


class Models:
    def __init__(self, counts, desc, d15, keep_bits):
        self.counts, self.desc, self.d15, self.keep = counts, desc, d15, keep_bits
        self.lin = np.log1p(counts[:, keep_bits].astype(np.float32))
        self.tree = np.hstack([counts[:, keep_bits].astype(np.float32), desc])
        self.mats = {"C2": self.tree}

    def add_variants(self, blocks):
        for name, block in blocks.items():
            self.mats[name] = np.hstack([self.tree, block])

    def predict(self, kind, params, tr, te, y, extra=None):
        """tr/te: index arrays into the dev table. extra: (X_lin, X_tree, y) rows appended to training (ChEMBL positives)."""
        if kind == "D15":
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced"))
            model.fit(self.d15[tr], y[tr])
            return model.predict_proba(self.d15[te])[:, 1]
        if kind == "C1":
            X, yy = self.lin[tr], y[tr]
            if extra is not None:
                X, yy = np.vstack([X, extra[0]]), np.r_[yy, extra[2]]
            model = LogisticRegression(C=params["C"], solver="liblinear", class_weight="balanced", max_iter=2000)
            model.fit(X, yy)
            return model.predict_proba(self.lin[te])[:, 1]
        X_all = self.mats[kind]
        X, yy = X_all[tr], y[tr]
        if extra is not None:
            X, yy = np.vstack([X, extra[1]]), np.r_[yy, extra[2]]
        model = HistGradientBoostingClassifier(learning_rate=params["lr"], max_leaf_nodes=params["leaves"], max_iter=params["iters"],
                                               min_samples_leaf=20, class_weight="balanced", random_state=SEED)
        model.fit(X, yy)
        return model.predict_proba(X_all[te])[:, 1]


def oof(models, kind, params, folds, y, extra=None):
    scores = np.zeros(len(y))
    for f in np.unique(folds):
        te, tr = np.where(folds == f)[0], np.where(folds != f)[0]
        scores[te] = models.predict(kind, params, tr, te, y, extra)
    return scores


def fold_rank(scores, folds):
    out = np.zeros(len(scores))
    for f in np.unique(folds):
        i = np.where(folds == f)[0]
        out[i] = rankdata(scores[i]) / len(i)
    return out


def summarise(name, scores, y, folds, w, novel_mask):
    per_fold = [roc_auc(y[folds == f], scores[folds == f]) for f in np.unique(folds)]
    ranks = fold_rank(scores, folds)
    ap = float(np.mean([average_precision_score(y[folds == f], scores[folds == f], sample_weight=w[folds == f]) for f in np.unique(folds)]))
    ef1 = float(np.mean([weighted_ef(y[folds == f], scores[folds == f], w[folds == f], 0.01) for f in np.unique(folds)]))
    row = {"model": name, "auc_mean": float(np.mean(per_fold)), "auc_sd": float(np.std(per_fold)), "auc_pooled_rank": roc_auc(y, ranks),
           "auc_novel": roc_auc(y[novel_mask], ranks[novel_mask]), "auc_analog": roc_auc(y[~novel_mask | (y == 0)], ranks[~novel_mask | (y == 0)]),
           "ap_weighted": ap, "ef1_weighted": ef1}
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--variants", action="store_true", help="also fit V1 (C2 + atom pairs + MACCS) and V2 (C2 + Gobbi Pharm2D)")
    args = ap.parse_args()
    ensure_directories()
    rng = np.random.default_rng(SEED)

    split = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    dev = split[split["split"] == "dev"].reset_index(drop=True)
    print(f"Dev rows: {len(dev)} ({int(dev.label.sum())} positives); locked rows are not loaded.")
    y, folds = dev["label"].to_numpy(), dev["dev_fold"].to_numpy().astype(int)
    w = np.where(y == 1, 1.0, dev["weight"].to_numpy())

    cache = DIRS["processed"] / "hts_features_dev.npz"
    if cache.exists() and (np.load(cache, allow_pickle=True)["cid"] == dev["cid"].to_numpy()).all():
        z = np.load(cache, allow_pickle=True)
        counts, desc = z["counts"], z["desc"]
        print("Loaded cached features.")
    else:
        print("Computing features (Morgan counts + RDKit descriptors); this takes several minutes...")
        counts, desc = compute_features(list(dev["smiles_std"]), args.workers)
        np.savez_compressed(cache, cid=dev["cid"].to_numpy(), counts=counts, desc=desc)
    desc = np.where(np.isfinite(desc), desc, np.nan)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]  # unsupervised: bit frequency only, no labels
    d15 = descriptor_table(dev["smiles_std"], False)[FROZEN_DESCRIPTORS].fillna(0).to_numpy()
    models = Models(counts, desc, d15, keep)
    if args.variants:
        xc = DIRS["processed"] / "hts_features_dev_extra.npz"
        if xc.exists() and (np.load(xc, allow_pickle=True)["cid"] == dev["cid"].to_numpy()).all():
            z = np.load(xc, allow_pickle=True)
            ap_c, mac, ph = z["ap"], z["mac"], z["ph"]
            print("Loaded cached variant features.")
        else:
            print("Computing atom-pair, MACCS and Pharm2D features (several minutes)...")
            ap_c, mac, ph = compute_extra(list(dev["smiles_std"]), args.workers)
            np.savez_compressed(xc, cid=dev["cid"].to_numpy(), ap=ap_c, mac=mac, ph=ph)
        blocks, info = variant_blocks(ap_c, mac, ph, len(dev))
        models.add_variants(blocks)
        print(f"Variant features: {info}")
    print(f"Features: {len(keep)} Morgan bits kept (of 2048), {desc.shape[1]} RDKit descriptors.")

    # ----- ChEMBL potent actives for C3 (training positives only)
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    ch_smiles = list(bench.loc[bench["class"] == "opener_potent", "smiles"])
    ch_counts, ch_desc = compute_features(ch_smiles, 1)
    ch_desc = np.where(np.isfinite(ch_desc), ch_desc, np.nan)
    extra = (np.log1p(ch_counts[:, keep].astype(np.float32)), np.hstack([ch_counts[:, keep].astype(np.float32), ch_desc]), np.ones(len(ch_smiles), dtype=int))

    # ----- nearest-neighbour baseline and novel stratum
    fps = bit_fps(dev["smiles_std"])
    nn = np.zeros(len(dev))
    for f in np.unique(folds):
        te, tr_pos = np.where(folds == f)[0], [i for i in np.where((folds != f) & (y == 1))[0]]
        ref = [fps[i] for i in tr_pos]
        nn[te] = [max(DataStructs.BulkTanimotoSimilarity(fps[i], ref)) for i in te]
    novel = (y == 1) & (nn < NOVEL_SIM)
    novel_mask = novel | (y == 0)
    print(f"Dev positives in the novel stratum (max Tanimoto to training positives < {NOVEL_SIM}): {int(novel.sum())} of {int(y.sum())}")

    results, preds = [], {"NN": nn}
    results.append(summarise("NN", nn, y, folds, w, novel_mask))
    preds["D15"] = oof(models, "D15", {}, folds, y)
    results.append(summarise("D15", preds["D15"], y, folds, w, novel_mask))

    grid_c1 = [{"C": c} for c in ([0.1] if args.quick else [0.01, 0.1, 1.0])]
    grid_c2 = [{"lr": lr, "leaves": lv, "iters": 60 if args.quick else 300} for lr in ([0.1] if args.quick else [0.05, 0.1]) for lv in ([15] if args.quick else [15, 31])]
    best = {}
    for kind, grid in (("C1", grid_c1), ("C2", grid_c2)):
        rows = []
        for params in grid:
            s = oof(models, kind, params, folds, y)
            row = summarise(f"{kind} {params}", s, y, folds, w, novel_mask)
            rows.append((row, params, s))
            print(f"  {row['model']}: mean fold AUC {row['auc_mean']:.3f}")
        row, params, s = max(rows, key=lambda r: r[0]["auc_mean"])
        best[kind] = {"params": params, "scores": s, "row": {**row, "model": kind}}
        results.append(best[kind]["row"])
        preds[kind] = s

    base = max(("C1", "C2"), key=lambda k: best[k]["row"]["auc_novel"])
    print(f"C3 builds on {base} (higher dev novel-stratum AUC) and adds {len(ch_smiles)} ChEMBL potent actives to each training set.")
    s3 = oof(models, base, best[base]["params"], folds, y, extra)
    row3 = summarise("C3", s3, y, folds, w, novel_mask)
    best["C3"] = {"params": {**best[base]["params"], "base": base}, "scores": s3, "row": row3}
    results.append(row3)
    preds["C3"] = s3

    order = ["C1", "C2", "C3"]
    if args.variants:
        for v in ("V1", "V2"):
            sv = oof(models, v, best["C2"]["params"], folds, y)
            rowv = summarise(v, sv, y, folds, w, novel_mask)
            best[v] = {"params": dict(best["C2"]["params"]), "scores": sv, "row": rowv}
            results.append(rowv)
            preds[v] = sv
            print(f"  {v} (C2 parameters): mean fold AUC {rowv['auc_mean']:.3f}")
        order = ["C1", "C2", "C3", "V1", "V2"]

    table = pd.DataFrame(results).round(4)
    print("\n=== DEV RESULTS (leave-one-fold-out; chance AUC 0.5; chance AP 0.0026) ===")
    print(table.to_string(index=False))

    # ----- final candidate by the declared rule
    top = max(best[k]["row"]["auc_novel"] for k in order)
    close = [k for k in order if best[k]["row"]["auc_novel"] >= top - 0.01]
    final = max(close, key=lambda k: (round(best[k]["row"]["ap_weighted"], 6), -order.index(k))) if len(close) > 1 else close[0]
    print(f"\nFinal candidate by the declared rule: {final} {best[final]['params']} (novel AUC {best[final]['row']['auc_novel']:.3f})")

    # ----- paired difference vs NN, shuffled control, PAINS check
    ranks = {k: fold_rank(v, folds) for k, v in preds.items()}
    clusters = dev["cluster"].to_numpy()
    d, ci = paired_ci(y, ranks[final], ranks["NN"], clusters, args.n_boot, rng)
    print(f"{final} minus NN (pooled out-of-fold rank AUC, cluster bootstrap): {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    if args.variants:
        for v in ("V1", "V2"):
            dv, civ = paired_ci(y, ranks[v], ranks["C2"], clusters, args.n_boot, rng)
            print(f"{v} minus C2 (pooled out-of-fold rank AUC, cluster bootstrap): {dv:+.3f} [{civ[0]:+.3f}, {civ[1]:+.3f}]  (a CI that includes 0 means no evidence the extra features help)")
    y_shuffled = y.copy()
    for f in np.unique(folds):
        i = np.where(folds == f)[0]
        y_shuffled[i] = rng.permutation(y[i])
    kind = best[final]["params"].get("base", final)
    shuffled = np.zeros(len(y))
    for f in np.unique(folds):
        te, tr = np.where(folds == f)[0], np.where(folds != f)[0]
        shuffled[te] = models.predict(kind, {k: v for k, v in best[final]["params"].items() if k != "base"}, tr, te, y_shuffled)
    print(f"Shuffled-label control (P.5 preview): pooled AUC {roc_auc(y, fold_rank(shuffled, folds)):.3f} (should be about 0.5)")
    keep_pains = (dev["pains"].to_numpy() == 0)
    print(f"PAINS check (P.4 preview): pooled AUC {roc_auc(y, ranks[final]):.3f} with PAINS compounds, {roc_auc(y[keep_pains], ranks[final][keep_pains]):.3f} without")
    w236 = dev["conf_2558"].to_numpy()
    for label in ("inactive", "active"):
        m = (y == 0) | (w236 == label)
        if (y[m] == 1).sum() >= 10:
            print(f"  positives {label} on W236L (n={int((y[m] == 1).sum())}): pooled AUC {roc_auc(y[m], ranks[final][m]):.3f}")

    table.to_csv(DIRS["reports"] / "hts_dev_results.csv", index=False)
    pd.DataFrame({"cid": dev["cid"], "label": y, "fold": folds, **{f"score_{k}": v for k, v in preds.items()}}).to_csv(DIRS["reports"] / "hts_dev_oof_scores.csv", index=False)
    (DIRS["reports"] / "hts_final_candidate.json").write_text(json.dumps({"candidate": final, "params": best[final]["params"], "uses_chembl": final == "C3", "variants_run": bool(args.variants),
                                                                          "best_params": {k: best[k]["params"] for k in order}}, indent=2), encoding="utf-8")
    print("\nSaved reports/hts_dev_results.csv, hts_dev_oof_scores.csv, hts_final_candidate.json. This is a dev result: log it, then freeze the candidate before the locked test.")


if __name__ == "__main__":
    main()
