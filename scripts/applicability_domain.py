#!/usr/bin/env python
"""
Applicability-domain (AD) flag for the frozen HTS model C2 (docs/experiment_log.md, E23, declared BEFORE this was run).

Question: does a label-free flag for "this compound is far from what C2 was trained on" identify compounds where C2 ranks worse?
The flag uses only the query compound and the training set, so it can be applied to any library.

Per compound (Morgan radius 2, 2048 bits, Tanimoto):
  sim_pos     max similarity to the reference POSITIVES              (informational; analogue support)
  sim_k5      mean of the 5 highest similarities to ALL reference compounds   (is the compound in the library's chemical space)
  n_out       number of the 15 frozen descriptors outside the reference 1st-99th percentile
Tiers (constants below, fixed before looking at any result):
  LESS_RELIABLE     sim_k5 < T_SIM  OR  n_out >= N_OUT         (T_SIM = 20th percentile of dev out-of-fold sim_k5, learned once, then frozen)
  ANALOG_SUPPORTED  not less reliable AND sim_pos >= 0.5
  IN_DOMAIN         everything else

Dev validation (default, never loads locked rows): for each dev fold the reference is the other four folds. C2 out-of-fold scores come
from reports/hts_dev_oof_scores.csv (within-fold rank percentiles, as in train_hts_models.py).
Pre-declared verdict: the flag is VALIDATED if AUC(not LESS_RELIABLE) - AUC(LESS_RELIABLE) >= 0.03, its cluster-bootstrap 95% CI lower
bound > 0, and LESS_RELIABLE holds >= 20 positives. Otherwise it is reported as NOT VALIDATED: informational only, no performance claim.

Library mode: python scripts/applicability_domain.py --library FILE.csv [--smiles-col smiles] [--include-locked]
  Reference = dev compounds (plus the locked compounds if --include-locked AND reports/hts_locked_done.json exists, i.e. the locked test is
  already consumed). Uses the frozen thresholds in reports/hts_ad_thresholds.json written by the dev validation.
Usage: python scripts/applicability_domain.py [--quick] [--n-boot 500]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from chem_utils import FROZEN_DESCRIPTORS, descriptor_table, standardize
from common import DIRS, ensure_directories
from metrics import roc_auc
from stats_utils import cluster_bootstrap

RDLogger.DisableLog("rdApp.*")

SEED = 2026
K_NEIGHBOURS = 5
SIM_Q = 20            # T_SIM = this percentile of dev out-of-fold sim_k5
N_OUT = 3             # descriptors outside the reference 1-99 percentile range
ANALOG_SIM = 0.5
MIN_DIFF, MIN_POS = 0.03, 20
TIERS = ["ANALOG_SUPPORTED", "IN_DOMAIN", "LESS_RELIABLE"]


# ----------------------------------------------------------------------------- features
def fingerprint_matrix(smiles):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mat = np.zeros((len(smiles), 2048), dtype=np.float32)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is not None:
            mat[i, list(gen.GetFingerprint(mol).GetOnBits())] = 1.0
    return mat


def similarity_features(query, ref, ref_pos, chunk=1000):
    """sim_pos and sim_k5 for each query row against the reference fingerprint matrices (Tanimoto via matrix product)."""
    ref_n, pos_n = ref.sum(1), ref_pos.sum(1)
    q_n = query.sum(1)
    sim_pos, sim_k5 = np.zeros(len(query), dtype=np.float32), np.zeros(len(query), dtype=np.float32)
    k = min(K_NEIGHBOURS, len(ref))
    for a in range(0, len(query), chunk):
        q = query[a:a + chunk]
        inter = q @ ref.T
        sim = inter / np.maximum(q_n[a:a + chunk, None] + ref_n[None, :] - inter, 1e-9)
        sim_k5[a:a + chunk] = np.partition(sim, -k, axis=1)[:, -k:].mean(1)
        inter_p = q @ ref_pos.T
        sim_pos[a:a + chunk] = (inter_p / np.maximum(q_n[a:a + chunk, None] + pos_n[None, :] - inter_p, 1e-9)).max(1)
    return sim_pos, sim_k5


def descriptor_bounds(desc_ref):
    return {c: (float(np.nanpercentile(desc_ref[c], 1)), float(np.nanpercentile(desc_ref[c], 99))) for c in FROZEN_DESCRIPTORS}


def count_outside(desc_query, bounds):
    out = np.zeros(len(desc_query), dtype=int)
    for c, (lo, hi) in bounds.items():
        v = desc_query[c].to_numpy(dtype=float)
        out += ((v < lo) | (v > hi)).astype(int)     # NaN compares False: a missing descriptor is not counted
    return out


def assign_tier(sim_pos, sim_k5, n_out, t_sim):
    tier = np.where(sim_pos >= ANALOG_SIM, "ANALOG_SUPPORTED", "IN_DOMAIN").astype(object)
    tier[(sim_k5 < t_sim) | (n_out >= N_OUT)] = "LESS_RELIABLE"
    return tier


# ----------------------------------------------------------------------------- evaluation helpers
def fold_rank(scores, folds):
    out = np.zeros(len(scores))
    for f in np.unique(folds):
        i = np.where(folds == f)[0]
        out[i] = rankdata(scores[i]) / len(i)
    return out


def weighted_ef(y, s, w, fraction=0.01):
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(w[order])
    top = order[: int(np.searchsorted(cum, fraction * cum[-1])) + 1]
    denom = (w * y).sum() * (w[top].sum() / w.sum())
    return float((w[top] * y[top]).sum() / denom) if denom > 0 else float("nan")


def safe_auc(y, s):
    return roc_auc(y, s) if y.sum() >= 2 and (1 - y).sum() >= 2 else np.nan


def clusters_for_dev(dev, fps_bits):
    if "cluster" in dev.columns:
        return dev["cluster"].astype(str).to_numpy()
    from evaluate_hts import clusters_for           # Butina on positives, every negative its own cluster
    from rdkit import DataStructs
    fps = []
    for row in fps_bits:
        v = DataStructs.ExplicitBitVect(2048)
        v.SetBitsFromList([int(i) for i in np.where(row > 0)[0]])
        fps.append(v)
    return clusters_for(fps, dev["label"].to_numpy())


# ----------------------------------------------------------------------------- dev validation
def run_dev(args):
    split = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    dev = split[split["split"] == "dev"].reset_index(drop=True)
    oof = pd.read_csv(DIRS["reports"] / "hts_dev_oof_scores.csv")[["cid", "score_C2"]]
    dev = dev.merge(oof, on="cid", how="left", validate="one_to_one")
    assert dev["score_C2"].notna().all(), "missing C2 out-of-fold scores for some dev compounds"
    if args.quick:
        dev = dev.sample(6000, random_state=SEED).reset_index(drop=True)
    y, folds = dev["label"].to_numpy().astype(int), dev["dev_fold"].to_numpy().astype(int)
    w = np.where(y == 1, 1.0, dev["weight"].to_numpy())
    print(f"Dev rows: {len(dev)} ({int(y.sum())} positives). Locked rows are not loaded.")

    fp = fingerprint_matrix(dev["smiles_std"].tolist())
    desc = descriptor_table(dev["smiles_std"].tolist(), False)[FROZEN_DESCRIPTORS]
    sim_pos, sim_k5, n_out = np.zeros(len(dev)), np.zeros(len(dev)), np.zeros(len(dev), dtype=int)
    for f in np.unique(folds):
        te, tr = np.where(folds == f)[0], np.where(folds != f)[0]
        trp = tr[y[tr] == 1]
        sim_pos[te], sim_k5[te] = similarity_features(fp[te], fp[tr], fp[trp])
        n_out[te] = count_outside(desc.iloc[te], descriptor_bounds(desc.iloc[tr]))
        print(f"  fold {f}: {len(te)} query vs {len(tr)} reference compounds done")

    t_sim = float(np.percentile(sim_k5, SIM_Q))
    tier = assign_tier(sim_pos, sim_k5, n_out, t_sim)
    clusters = clusters_for_dev(dev, fp)
    ranks = fold_rank(dev["score_C2"].to_numpy(), folds)
    rng = np.random.default_rng(SEED)

    print(f"\nFrozen T_SIM (20th percentile of dev out-of-fold sim_k5) = {t_sim:.3f}; N_OUT >= {N_OUT}")
    print("\ntier              n_all  n_pos  pos_share   C2 AUC [95% CI]        reweighted EF1%")
    rows = []
    for t in TIERS:
        m = tier == t
        n_pos = int(y[m].sum())
        if n_pos >= 2 and (1 - y[m]).sum() >= 2:
            vals = cluster_bootstrap(y[m], clusters[m], lambda i, yy=y[m], ss=ranks[m]: roc_auc(yy[i], ss[i]), args.n_boot, rng)
            lo, hi = (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if len(vals) >= 50 else (np.nan, np.nan)
        else:
            lo = hi = np.nan
        auc = safe_auc(y[m], ranks[m])
        ef = weighted_ef(y[m], ranks[m], w[m]) if n_pos else np.nan
        rows.append({"tier": t, "n": int(m.sum()), "n_pos": n_pos, "auc": auc, "ci_lo": lo, "ci_hi": hi, "ef1_weighted": ef})
        print(f"{t:17s} {int(m.sum()):6d} {n_pos:6d} {n_pos / max(m.sum(), 1):9.4f}   {auc:6.3f} [{lo:.3f}, {hi:.3f}]     {ef:6.1f}")

    # pre-declared contrast: not LESS_RELIABLE vs LESS_RELIABLE
    flag = tier == "LESS_RELIABLE"

    def contrast(idx):
        a = safe_auc(y[idx][~flag[idx]], ranks[idx][~flag[idx]])
        b = safe_auc(y[idx][flag[idx]], ranks[idx][flag[idx]])
        return a - b

    obs = contrast(np.arange(len(y)))
    boot = cluster_bootstrap(y, clusters, contrast, args.n_boot, rng)
    boot = boot[np.isfinite(boot)]
    ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))) if len(boot) >= 50 else (np.nan, np.nan)
    n_pos_flag = int(y[flag].sum())
    validated = bool(np.isfinite(obs) and obs >= MIN_DIFF and ci[0] > 0 and n_pos_flag >= MIN_POS)
    print(f"\nAUC(not LESS_RELIABLE) - AUC(LESS_RELIABLE) = {obs:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]; positives flagged: {n_pos_flag}")
    print("VERDICT:", "VALIDATED (flag identifies compounds where C2 ranks worse)" if validated
          else "NOT VALIDATED: report the flag as informational only; no performance claim")

    # descriptive: C2 AUC by similarity-to-positives bin, negatives binned the same way (no label-dependent stratum)
    print("\nDescriptive: C2 AUC by sim_pos bin (positives AND negatives binned by their own similarity)")
    bins = []
    for lo_, hi_ in [(0, .2), (.2, .25), (.25, .3), (.3, .4), (.4, .5), (.5, 1.01)]:
        m = (sim_pos >= lo_) & (sim_pos < hi_)
        a = safe_auc(y[m], ranks[m]) if y[m].sum() >= 5 else np.nan
        bins.append({"bin": f"[{lo_:.2f},{hi_:.2f})", "n": int(m.sum()), "n_pos": int(y[m].sum()), "auc": a})
        print(f"  [{lo_:.2f},{hi_:.2f})  n={int(m.sum()):6d}  pos={int(y[m].sum()):4d}  AUC={a:.3f}")

    DIRS["reports"].mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DIRS["reports"] / "hts_ad_dev_validation.csv", index=False)
    dev.assign(sim_pos=sim_pos, sim_k5=sim_k5, n_out=n_out, tier=tier)[["cid", "label", "dev_fold", "score_C2", "sim_pos", "sim_k5", "n_out", "tier"]] \
        .to_csv(DIRS["reports"] / "hts_ad_dev_flags.csv", index=False)
    thresholds = {"T_SIM": t_sim, "SIM_Q": SIM_Q, "N_OUT": N_OUT, "ANALOG_SIM": ANALOG_SIM, "K_NEIGHBOURS": K_NEIGHBOURS,
                  "dev_verdict": "VALIDATED" if validated else "NOT VALIDATED",
                  "contrast": {"diff": float(obs), "ci95": list(ci), "n_pos_less_reliable": n_pos_flag}, "bins": bins, "quick": bool(args.quick)}
    (DIRS["reports"] / "hts_ad_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print("\nSaved reports/hts_ad_dev_validation.csv, hts_ad_dev_flags.csv, hts_ad_thresholds.json (thresholds are now frozen).")


# ----------------------------------------------------------------------------- library mode
def run_library(args):
    th_path = DIRS["reports"] / "hts_ad_thresholds.json"
    if not th_path.exists():
        raise SystemExit("Run the dev validation first (python scripts/applicability_domain.py): it writes the frozen thresholds.")
    th = json.loads(th_path.read_text(encoding="utf-8"))
    if th.get("quick"):
        raise SystemExit("hts_ad_thresholds.json came from --quick; rerun the full dev validation first.")
    split = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    use_locked = args.include_locked and (DIRS["reports"] / "hts_locked_done.json").exists()
    if args.include_locked and not use_locked:
        print("hts_locked_done.json not found: the locked test is not consumed, so locked compounds are NOT used as reference.")
    ref = split if use_locked else split[split["split"] == "dev"]
    ref = ref.reset_index(drop=True)
    print(f"Reference: {len(ref)} labelled HTS compounds ({'dev + locked' if use_locked else 'dev only'}); thresholds from dev validation.")

    lib = pd.read_csv(args.library)
    std = []
    for s in lib[args.smiles_col]:
        mol = standardize(s)
        std.append(Chem.MolToSmiles(mol) if mol is not None else None)
    lib["smiles_std_ad"] = std
    ok = lib["smiles_std_ad"].notna().to_numpy()
    print(f"Library: {len(lib)} rows, {int((~ok).sum())} could not be standardised (tier UNKNOWN).")

    fp_ref = fingerprint_matrix(ref["smiles_std"].tolist())
    ref_pos = fp_ref[ref["label"].to_numpy() == 1]
    desc_ref = descriptor_table(ref["smiles_std"].tolist(), False)[FROZEN_DESCRIPTORS]
    bounds = descriptor_bounds(desc_ref)

    q_smiles = lib.loc[ok, "smiles_std_ad"].tolist()
    sim_pos, sim_k5 = similarity_features(fingerprint_matrix(q_smiles), fp_ref, ref_pos)
    n_out = count_outside(descriptor_table(q_smiles, False)[FROZEN_DESCRIPTORS], bounds)
    tier = assign_tier(sim_pos, sim_k5, n_out, th["T_SIM"])

    lib["ad_sim_pos"] = np.nan
    lib["ad_sim_k5"] = np.nan
    lib["ad_n_desc_outside"] = np.nan
    lib["ad_tier"] = "UNKNOWN"
    lib.loc[ok, "ad_sim_pos"], lib.loc[ok, "ad_sim_k5"], lib.loc[ok, "ad_n_desc_outside"] = sim_pos, sim_k5, n_out
    lib.loc[ok, "ad_tier"] = tier
    lib["ad_dev_verdict"] = th["dev_verdict"]
    out = args.out or str(DIRS["reports"] / "ad_flags_library.csv")
    lib.drop(columns=["smiles_std_ad"]).to_csv(out, index=False)
    print(lib["ad_tier"].value_counts().to_string())
    print(f"Dev verdict for this flag: {th['dev_verdict']}. Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smoke test on a 6,000-compound dev subsample (thresholds written but unusable)")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--library", help="CSV of compounds to flag (library mode)")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--include-locked", action="store_true", help="library mode: also use locked compounds as reference (only if the locked test is done)")
    ap.add_argument("--out")
    args = ap.parse_args()
    ensure_directories()
    run_library(args) if args.library else run_dev(args)


if __name__ == "__main__":
    main()
