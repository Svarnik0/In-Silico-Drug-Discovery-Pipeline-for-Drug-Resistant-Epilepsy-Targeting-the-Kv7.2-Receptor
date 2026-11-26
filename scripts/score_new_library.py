#!/usr/bin/env python
"""
Score a NEW compound library (a vendor catalogue you downloaded) with the frozen C2 model, add the applicability tier, and write the table that the
Phase 3 filters read. Declared in E31 before any real run.

What it does, in order
  1  Read the catalogue in chunks (CSV/TSV, .gz fine). Standardise each structure, drop failures, drop duplicates (InChIKey connectivity block),
     keep only compounds with MIN_HEAVY..MAX_HEAVY heavy atoms (default 12-40, a relevance/speed filter).
  2  Drop every compound already in the HTS data (dev + locked): those have measured labels. (--keep-hts keeps them.)
  3  Fit the FINAL C2 model once: parameters from reports/hts_final_candidate.json (the script stops if the candidate is not plain C2), trained on dev
     + locked rows (allowed: the single locked test is done; no locked rows are evaluated here), saved to models/c2_final.joblib and reused later.
  4  Score every library compound; keep the top --top by score.
  5  For the kept compounds add: score_pct (rank percentile inside the scored library), est_precision_hts (share of HTS-library dev compounds
     that were positive among those whose out-of-fold C2 score was >= this score; NaN if fewer than 20 such compounds), and the applicability tier
     (frozen thresholds from reports/hts_ad_thresholds.json, reference = dev + locked HTS compounds).
  6  Write reports/new_candidates.csv in the same column layout as top_candidates.csv, so the Phase 3 scripts run on it unchanged, plus a vendor/source column.
Availability: every compound comes from the catalogue, so avail_status is IN_CATALOGUE by construction (stock and price are the vendor's business).

READ THIS: C2's AUC on chemically novel compounds was about 0.55 on the AID 2603 subset (E22) and the tier gap was 0.06-0.07 AUC. A vendor library is not the
HTS library, so est_precision_hts is a statement about the HTS library only. Treat the output as a ranked list of hypotheses, not predicted actives.

Usage: python scripts/score_new_library.py --library catalogue.csv --smiles-col smiles --id-col id [--source-col vendor] [--max-rows 20000] [--workers 4]
       (first run a small test: --max-rows 20000; descriptors cost about 20-50 ms per compound, so 100,000 compounds take roughly 20-60 minutes)
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.ensemble import HistGradientBoostingClassifier

from admet_common import connectivity_key
from applicability_domain import (FROZEN_DESCRIPTORS, assign_tier, count_outside, descriptor_bounds, fingerprint_matrix, similarity_features)
from chem_utils import descriptor_table, standardize
from common import DIRS, PROJECT_DIR, ensure_directories
from report_scores_with_tier import LABEL
from train_hts_models import compute_features

RDLogger.DisableLog("rdApp.*")
SEED = 2026
MIN_N_PRECISION = 20


def load_features(frame, name, workers):
    cache = DIRS["processed"] / f"hts_features_{name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if (z["cid"] == frame["cid"].to_numpy()).all():
            return z["counts"], z["desc"]
    print(f"Computing {name} features (several minutes)...")
    c, d = compute_features(list(frame["smiles_std"]), workers)
    np.savez_compressed(cache, cid=frame["cid"].to_numpy(), counts=c, desc=d)
    return c, d


def fit_final(split, use_locked, cand, workers):
    path = PROJECT_DIR / "models" / "c2_final.joblib"
    if path.exists():
        d = joblib.load(path)
        print(f"Reusing {path.name}: trained on {d['n_train']} HTS compounds ({d['n_pos']} positives), locked rows included: {d['used_locked']}")
        return d
    if cand["candidate"] != "C2" or cand.get("uses_chembl"):
        raise SystemExit(f"hts_final_candidate.json says the final candidate is {cand['candidate']} (ChEMBL actives: {cand.get('uses_chembl')}); this script "
                         "implements plain C2 only. Stop here and tell me, rather than scoring with a different model.")
    p = cand["params"]
    dev = split[split["split"] == "dev"].reset_index(drop=True)
    parts = [(dev, "dev")]
    if use_locked:
        parts.append((split[split["split"] == "locked"].reset_index(drop=True), "locked"))
    cs, ds, ys = [], [], []
    for frame, name in parts:
        c, d = load_features(frame, name, workers)
        cs.append(c)
        ds.append(d)
        ys.append(frame["label"].to_numpy().astype(int))
    counts, desc, y = np.vstack(cs), np.vstack(ds), np.concatenate(ys)
    desc = np.where(np.isfinite(desc), desc, np.nan)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = np.hstack([counts[:, keep].astype(np.float32), desc])
    model = HistGradientBoostingClassifier(learning_rate=p["lr"], max_leaf_nodes=p["leaves"], max_iter=p["iters"], min_samples_leaf=20,
                                           class_weight="balanced", random_state=SEED).fit(X, y)
    d = {"model": model, "keep": keep, "params": p, "n_train": int(len(y)), "n_pos": int(y.sum()), "used_locked": bool(use_locked)}
    (PROJECT_DIR / "models").mkdir(exist_ok=True)
    joblib.dump(d, path)
    print(f"Fitted final C2 on {len(y)} HTS compounds ({int(y.sum())} positives), parameters {p}; saved models/c2_final.joblib")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True)
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--id-col", default=None)
    ap.add_argument("--source-col", default=None)
    ap.add_argument("--sep", default=None, help="column separator (default: sniffed; use '\\t' for tab)")
    ap.add_argument("--max-rows", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--top", type=int, default=2000)
    ap.add_argument("--min-heavy", type=int, default=12)
    ap.add_argument("--max-heavy", type=int, default=40)
    ap.add_argument("--keep-hts", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(PROJECT_DIR / "reports" / "new_candidates.csv"))
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]

    th = json.loads((R / "hts_ad_thresholds.json").read_text(encoding="utf-8"))
    if th.get("quick"):
        raise SystemExit("hts_ad_thresholds.json came from --quick; run the full applicability_domain.py first.")
    split = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    use_locked = (R / "hts_locked_done.json").exists()
    ref = (split if use_locked else split[split["split"] == "dev"]).reset_index(drop=True)
    print(f"HTS reference: {len(ref)} compounds ({'dev + locked' if use_locked else 'dev only, the locked test is not done'}), {int(ref['label'].sum())} positives.")
    cand = json.loads((R / "hts_final_candidate.json").read_text(encoding="utf-8"))
    final = fit_final(split, use_locked, cand, a.workers)
    model, keep = final["model"], final["keep"]

    # sanity print (not a gate): where do the literature Kv7 openers land? C2 was trained on HTS data only, so a low value is informative, not a failure.
    ctrl = {"retigabine": "CCOC(=O)Nc1ccc(NCc2ccc(F)cc2)cc1N", "ICA-27243": "O=C(Nc1ccc(Cl)nc1)c1ccc(F)c(F)c1",
            "ICA-069673 (SMILES unverified)": "O=C(Nc1cnc(Cl)nc1)c1ccc(F)c(F)c1"}
    cc, cd = compute_features(list(ctrl.values()), 1)
    cs = model.predict_proba(np.hstack([cc[:, keep].astype(np.float32), np.where(np.isfinite(cd), cd, np.nan)]))[:, 1]
    oof_sorted = np.sort(pd.read_csv(R / "hts_dev_oof_scores.csv")["score_C2"].to_numpy())
    for (name, _), sc in zip(ctrl.items(), cs):
        print(f"  literature control {name}: C2 {sc:.3f}, above {100 * np.searchsorted(oof_sorted, sc) / len(oof_sorted):.1f} % of HTS dev out-of-fold scores")

    hts_keys = set()
    for s in ref["smiles_std"]:
        m = Chem.MolFromSmiles(s)
        k = connectivity_key(m) if m is not None else None
        if k:
            hts_keys.add(k)

    seen, top, all_scores = set(), pd.DataFrame(), []
    n = {"read": 0, "bad": 0, "size": 0, "dup": 0, "in_hts": 0, "scored": 0}
    t0 = time.time()
    sep, skip = a.sep, 0
    with open(a.library, "r", encoding="utf-8-sig", errors="replace") as fh:   # Excel-style first line "sep=," (as in the Enamine file)
        first = fh.readline().strip()
    if first.lower().startswith("sep="):
        sep, skip = (first[4:] or ",") if sep is None else sep, 1
        print(f"First line '{first}' is an Excel separator hint: skipped, separator '{sep}'.")
    reader = pd.read_csv(a.library, sep=sep, engine="python" if sep is None else "c", chunksize=a.chunk, skiprows=skip)
    for chunk in reader:
        if n["read"] >= a.max_rows:
            break
        chunk = chunk.head(a.max_rows - n["read"])
        n["read"] += len(chunk)
        rows = []
        for i, r in chunk.iterrows():
            mol = standardize(r[a.smiles_col])
            if mol is None:
                n["bad"] += 1
                continue
            if not (a.min_heavy <= mol.GetNumHeavyAtoms() <= a.max_heavy):
                n["size"] += 1
                continue
            k = connectivity_key(mol)
            if k is None or k in seen:
                n["dup"] += 1
                continue
            seen.add(k)
            if k in hts_keys and not a.keep_hts:
                n["in_hts"] += 1
                continue
            rows.append({"cid": str(r[a.id_col]) if a.id_col else f"row{i}", "smiles": Chem.MolToSmiles(mol),
                         "source": (r[a.source_col] if a.source_col else "catalogue")})
        if not rows:
            continue
        df = pd.DataFrame(rows)
        c, d = compute_features(list(df["smiles"]), a.workers)
        d = np.where(np.isfinite(d), d, np.nan)
        df["score_C2"] = model.predict_proba(np.hstack([c[:, keep].astype(np.float32), d]))[:, 1]
        all_scores.append(df["score_C2"].to_numpy(dtype=np.float32))
        n["scored"] += len(df)
        top = pd.concat([top, df]).sort_values("score_C2", ascending=False).head(a.top)
        print(f"  read {n['read']}, scored {n['scored']} ({time.time() - t0:.0f} s)")
        sys.stdout.flush()
    if not n["scored"]:
        raise SystemExit(f"Nothing was scored. Counts: {n}")
    print(f"Counts: {n}")
    allsc = np.sort(np.concatenate(all_scores))
    top = top.reset_index(drop=True)
    top["score_pct"] = np.searchsorted(allsc, top["score_C2"].to_numpy(), side="left") / len(allsc)

    # what the same score meant inside the HTS library (dev out-of-fold)
    oof = pd.read_csv(R / "hts_dev_oof_scores.csv")
    order = np.argsort(oof["score_C2"].to_numpy())
    s_sorted, y_sorted = oof["score_C2"].to_numpy()[order], oof["label"].to_numpy()[order].astype(int)
    pos_from_top = np.cumsum(y_sorted[::-1])[::-1]
    idx = np.searchsorted(s_sorted, top["score_C2"].to_numpy(), side="left")
    n_ge = len(s_sorted) - idx
    prec = np.where(n_ge >= MIN_N_PRECISION, pos_from_top[np.minimum(idx, len(s_sorted) - 1)] / np.maximum(n_ge, 1), np.nan)
    top["n_dev_ge"], top["est_precision_hts"] = n_ge, np.round(prec, 3)

    fp_ref = fingerprint_matrix(ref["smiles_std"].tolist())
    sim_pos, sim_k5 = similarity_features(fingerprint_matrix(top["smiles"].tolist()), fp_ref, fp_ref[ref["label"].to_numpy() == 1])
    desc_ref = descriptor_table(ref["smiles_std"].tolist(), False)[FROZEN_DESCRIPTORS]
    n_out = count_outside(descriptor_table(top["smiles"].tolist(), False)[FROZEN_DESCRIPTORS], descriptor_bounds(desc_ref))
    top["tier"] = assign_tier(sim_pos, sim_k5, n_out, th["T_SIM"])
    top["tier_label"] = top["tier"].map(LABEL)
    top["sim_k5"], top["sim_pos"], top["n_desc_outside"] = np.round(sim_k5, 3), np.round(sim_pos, 3), n_out
    top["avail_status"] = "IN_CATALOGUE"
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    cols = ["rank", "cid", "smiles", "score_C2", "score_pct", "tier", "tier_label", "sim_k5", "sim_pos", "n_desc_outside", "est_precision_hts", "n_dev_ge", "source", "avail_status"]
    top[cols].to_csv(a.out, index=False)
    print(f"\nTier mix of the top {len(top)}: {top['tier'].value_counts().to_dict()}")
    print(f"Score quantiles over {len(allsc)} scored compounds: " + ", ".join(f"{q}%={np.quantile(allsc, q / 100):.3f}" for q in (50, 90, 99, 99.9)))
    print(top[["rank", "cid", "score_C2", "score_pct", "tier", "est_precision_hts", "n_dev_ge"]].head(15).to_string(index=False))
    print(f"\nSaved {a.out}. Next: predict_admet.py / predict_safety.py / practical_filters.py with --library on this file, then build_phase3_table.py --tag new.")
    print("Reminder: est_precision_hts describes the HTS library only; LESS_RELIABLE compounds are far from anything C2 has seen.")


if __name__ == "__main__":
    main()