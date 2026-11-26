#!/usr/bin/env python
"""
Use the wild-type counter-screen results (docs/wt_counterscreen_plan.md, E24/E25). Run it only AFTER the wet-lab results exist.

Input: data/processed/counterscreen_results.csv, one row per tested compound (columns; extra columns are ignored):
    cid                 same ids as reports/counterscreen_candidates.csv (controls use their names)
    wt_pct_increase     peak % rise of current at -35 mV on wild-type KCNQ2 (best tested concentration)
    wt_conc_uM          lowest concentration (uM) that gave that rise
    n_cells             cells recorded
    xe991_blocked       1 if XE991 abolished the rise, 0 if not, blank if not tested
    parental_effect     1 if the compound changed current in parental (non-KCNQ2) cells, 0 if not
    qc_pass             1 if seal/run-down/vehicle controls were fine, 0 otherwise

Step 1  classify each compound with the PRE-DECLARED rules (constants below; do not edit after seeing results):
        REAL_WT_ACTIVE      rise >= 30 %, conc <= 10 uM, >= 4 cells, XE991-blocked, no parental effect
        ARTEFACT_INACTIVE   >= 4 cells, QC ok, rise < 30 % at >= 10 uM tested  -> no wild-type activity, so the flux positive was not a real opener
        ARTEFACT_NONKCNQ    effect present but in parental cells or not XE991-blocked
        INCONCLUSIVE        everything else (too few cells, QC fail, untested XE991/parental on a hit)
Step 2  assay validity: the G4 literature controls must come out REAL_WT_ACTIVE, otherwise every verdict is voided.
Step 3  group verdicts G1/G2 (needs >= MIN_DECIDED decided compounds): real share >= 60 % "mostly real", <= 25 % "mostly artefact", else "mixed".
        G3 (matched HTS-inactive) real share is the false-negative check.
Step 4  labels: writes data/processed/hts_labels_corrected.csv (label_original, label_corrected, evidence) - tested artefacts dropped (default) or set to 0.
Step 5  frozen-C2 check on the confirmed compounds (descriptive; G1 is range-restricted at the top of C2, so AUC inside G1 says little).
Step 6  (--retrain) dev-only retrain with the C2 parameters on the corrected labels. This is a NEW FORK (declare it in the log first).
        It is judged on (a) dev rows whose labels did not change, (b) the confirmed compounds. It is NOT judged against the old HTS labels:
        removing artefacts from the evaluation set is the point, and a model that stops ranking artefacts high will look worse there.
        Class-level adjustment (--class-weight W, default 1 = off) is applied only if the G1 verdict is "mostly artefact": untested dev positives
        matching the thiocarbonyl patterns get training weight W. The locked rows are never touched by this script.

Usage:  python scripts/apply_counterscreen.py                       (steps 1-5)
        python scripts/apply_counterscreen.py --retrain [--class-weight 0.5] [--artefact-handling drop|zero]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import DIRS, ensure_directories
from metrics import roc_auc

SEED = 2026
WT_RISE, WT_CONC, MIN_CELLS = 30.0, 10.0, 4          # pre-declared in E24
MOSTLY_REAL, MOSTLY_ARTEFACT = 0.60, 0.25
MIN_DECIDED = {"G1": 8, "G2": 4}
C2_PARAMS = {"lr": 0.05, "leaves": 15, "iters": 300}  # frozen C2
THIO_PATTERNS = ["thiocarbonyl_any", "thiourea", "thioamide"]


def classify(r) -> tuple[str, str]:
    n = r.get("n_cells", np.nan)
    rise, conc = r.get("wt_pct_increase", np.nan), r.get("wt_conc_uM", np.nan)
    qc = r.get("qc_pass", np.nan)
    if not np.isfinite(n) or n < MIN_CELLS or qc == 0 or not np.isfinite(rise):
        return "INCONCLUSIVE", "too few cells, QC fail or missing measurement"
    hit = rise >= WT_RISE and (not np.isfinite(conc) or conc <= WT_CONC)
    if hit:
        if r.get("parental_effect") == 1:
            return "ARTEFACT_NONKCNQ", "rise also present in parental cells"
        if r.get("xe991_blocked") == 0:
            return "ARTEFACT_NONKCNQ", "rise not blocked by XE991"
        if r.get("xe991_blocked") == 1 and r.get("parental_effect") == 0:
            return "REAL_WT_ACTIVE", "rise >= 30 %, XE991-blocked, absent in parental"
        return "INCONCLUSIVE", "wild-type rise but XE991 or parental control missing"
    if np.isfinite(conc) and conc >= WT_CONC:
        return "ARTEFACT_INACTIVE", "no wild-type activity at >= 10 uM"
    return "INCONCLUSIVE", "inactive but not tested up to 10 uM"


def group_verdict(labels: pd.Series, group: str) -> dict:
    decided = labels[labels.isin(["REAL_WT_ACTIVE", "ARTEFACT_INACTIVE", "ARTEFACT_NONKCNQ"])]
    n_real, n = int((decided == "REAL_WT_ACTIVE").sum()), len(decided)
    out = {"n_tested": int(len(labels)), "n_decided": n, "n_real": n_real, "n_inconclusive": int(len(labels) - n)}
    if n:  # Wilson 95 % interval for the real share
        p, z = n_real / n, 1.96
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        out.update(real_share=p, wilson_lo=float(c - h), wilson_hi=float(c + h))
    if group in MIN_DECIDED and n < MIN_DECIDED[group]:
        out["verdict"] = "insufficient"
    elif group in MIN_DECIDED:
        p = n_real / n
        out["verdict"] = "mostly real" if p >= MOSTLY_REAL else ("mostly artefact" if p <= MOSTLY_ARTEFACT else "mixed")
    return out


def within_fold_rank(score, folds):
    r = np.zeros(len(score))
    for f in np.unique(folds):
        i = np.where(folds == f)[0]
        r[i] = rankdata(score[i]) / len(i)
    return r


def retrain(dev, labels_new, weights, folds, args):
    """Out-of-fold C2 scores with per-row labels/weights; rows with weight 0 are excluded from training (not from scoring)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    z = np.load(DIRS["processed"] / "hts_features_dev.npz", allow_pickle=True)
    if not (z["cid"].astype(str) == dev["cid"].astype(str).to_numpy()).all():
        raise SystemExit("hts_features_dev.npz rows do not match hts_split.csv dev rows; rebuild with train_hts_models.py.")
    counts, desc = z["counts"], np.where(np.isfinite(z["desc"]), z["desc"], np.nan)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = np.hstack([counts[:, keep].astype(np.float32), desc])
    out = np.zeros(len(dev))
    for f in np.unique(folds):
        te = np.where(folds == f)[0]
        tr = np.where((folds != f) & (weights > 0))[0]
        m = HistGradientBoostingClassifier(learning_rate=C2_PARAMS["lr"], max_leaf_nodes=C2_PARAMS["leaves"], max_iter=C2_PARAMS["iters"],
                                           min_samples_leaf=20, class_weight="balanced", random_state=SEED)
        m.fit(X[tr], labels_new[tr], sample_weight=weights[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
        print(f"  fold {f}: trained on {len(tr)} rows")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--class-weight", type=float, default=1.0)
    ap.add_argument("--artefact-handling", choices=["drop", "zero"], default="drop")
    args = ap.parse_args()
    ensure_directories()
    R, P = DIRS["reports"], DIRS["processed"]
    res_path = args.results or str(P / "counterscreen_results.csv")
    try:
        res = pd.read_csv(res_path)
    except FileNotFoundError:
        raise SystemExit(f"{res_path} not found. The wet-lab results do not exist yet; nothing to apply.")
    cand = pd.read_csv(R / "counterscreen_candidates.csv")
    res["cid"], cand["cid"] = res["cid"].astype(str), cand["cid"].astype(str)
    df = cand[["group", "cid"] + [c for c in ("label", "cluster", "dev_fold", "c2_rank", "smiles") if c in cand.columns]].merge(
        res, on="cid", how="left", validate="one_to_one")
    cls = [classify(r) for r in df.to_dict("records")]
    df["verdict"], df["why"] = [c[0] for c in cls], [c[1] for c in cls]
    df.loc[df["wt_pct_increase"].isna(), ["verdict", "why"]] = ["NOT_TESTED", "no result row"]

    # step 2: assay validity
    ctrl = df[(df["group"] == "G4") & df["cid"].str.contains("retigabine|ICA", case=False)]
    valid = bool(len(ctrl)) and bool((ctrl["verdict"] == "REAL_WT_ACTIVE").all())
    print(f"Assay validity (retigabine/ICA controls all REAL_WT_ACTIVE): {'PASS' if valid else 'FAIL - every verdict below is void'}")
    print(df.groupby(["group", "verdict"]).size().unstack(fill_value=0).to_string())

    summary = {"assay_valid": valid, "groups": {}}
    for g in ("G1", "G2", "G3", "G4"):
        summary["groups"][g] = group_verdict(df.loc[df["group"] == g, "verdict"], g)
        print(g, summary["groups"][g])
    if not valid:
        print("Fix the assay before using anything: no labels are written.")
        (R / "counterscreen_summary_results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
        df.to_csv(R / "counterscreen_verdicts.csv", index=False)
        return
    g3 = summary["groups"]["G3"]
    if g3.get("n_real", 0):
        print(f"WARNING: {g3['n_real']} matched HTS-INACTIVE compound(s) are real wild-type openers: the HTS also misses real positives (false negatives).")

    # step 4: corrected labels
    split = pd.read_csv(P / "hts_split.csv")
    dev = split[split["split"] == "dev"].reset_index(drop=True)
    dev["cid"] = dev["cid"].astype(str)
    ver = df.set_index("cid")["verdict"]
    dev["verdict"] = dev["cid"].map(ver)
    dev["label_original"] = dev["label"].astype(int)
    art = dev["verdict"].isin(["ARTEFACT_INACTIVE", "ARTEFACT_NONKCNQ"]) & (dev["label_original"] == 1)
    dev["label_corrected"] = dev["label_original"]
    dev["evidence"] = np.where(art, "counter-screen artefact", np.where(dev["verdict"] == "REAL_WT_ACTIVE", "counter-screen confirmed", ""))
    dev.loc[art & (args.artefact_handling == "zero"), "label_corrected"] = 0
    dev.loc[art & (args.artefact_handling == "drop"), "label_corrected"] = -1   # -1 = excluded from training and evaluation
    dev[["cid", "label_original", "label_corrected", "evidence", "verdict"]].to_csv(P / "hts_labels_corrected.csv", index=False)
    print(f"Corrected labels: {int(art.sum())} dev positives are counter-screen artefacts ({args.artefact_handling}); "
          f"{int((dev['verdict'] == 'REAL_WT_ACTIVE').sum())} confirmed real.")

    # step 5: frozen C2 on confirmed compounds (descriptive)
    flags = pd.read_csv(R / "hts_ad_dev_flags.csv")
    flags["cid"] = flags["cid"].astype(str)
    dev = dev.merge(flags[["cid", "score_C2"]], on="cid", how="left")
    folds = dev["dev_fold"].to_numpy().astype(int)
    dev["c2_rank"] = within_fold_rank(dev["score_C2"].to_numpy(), folds)
    conf = dev[dev["verdict"].isin(["REAL_WT_ACTIVE", "ARTEFACT_INACTIVE", "ARTEFACT_NONKCNQ"]) & (dev["label_original"] == 1)]
    y_conf = (conf["verdict"] == "REAL_WT_ACTIVE").astype(int).to_numpy()
    if y_conf.sum() >= 4 and (1 - y_conf).sum() >= 4:
        a = roc_auc(y_conf, conf["c2_rank"].to_numpy())
        summary["frozen_c2_real_vs_artefact_auc"] = a
        print(f"Frozen C2 within-fold rank, REAL vs ARTEFACT among tested HTS positives: AUC {a:.3f} (n={len(conf)}; tiny and top-range-restricted, descriptive only)")
    else:
        print("Too few confirmed real / artefact compounds for a C2 check (need >= 4 of each).")

    # step 6: retrain
    if args.retrain:
        w = np.ones(len(dev))
        w[art.to_numpy() & (args.artefact_handling == "drop")] = 0.0
        y_new = dev["label_corrected"].clip(lower=0).to_numpy().astype(int)
        v1 = summary["groups"]["G1"].get("verdict")
        if args.class_weight != 1.0 and v1 == "mostly artefact":
            from rdkit import Chem
            from explore_hts_substructures import PATTERNS
            pats = [Chem.MolFromSmarts(PATTERNS[k][0]) for k in THIO_PATTERNS]
            mols = [Chem.MolFromSmiles(s) for s in dev["smiles_std"]]
            thio = np.array([any(m is not None and m.HasSubstructMatch(p) for p in pats) for m in mols])
            sel = thio & (dev["label_original"].to_numpy() == 1) & dev["verdict"].isna().to_numpy()
            w[sel] = args.class_weight
            print(f"Class-level adjustment: {int(sel.sum())} untested thiocarbonyl positives get weight {args.class_weight} (G1 verdict: mostly artefact).")
        elif args.class_weight != 1.0:
            print(f"Class-level adjustment NOT applied (G1 verdict is '{v1}', not 'mostly artefact').")
        print("Retraining C2 parameters on corrected labels, dev only, same folds:")
        s_new = retrain(dev, y_new, w, folds, args)
        s_old = dev["score_C2"].to_numpy()
        r_new, r_old = within_fold_rank(s_new, folds), within_fold_rank(s_old, folds)
        untouched = (dev["evidence"] == "").to_numpy() & (w == 1.0)
        y0 = dev["label_original"].to_numpy()
        rows = {"untouched_rows_auc_old": roc_auc(y0[untouched], r_old[untouched]), "untouched_rows_auc_new": roc_auc(y0[untouched], r_new[untouched])}
        ci = conf.index.to_numpy()
        if len(ci) and y_conf.sum() >= 4 and (1 - y_conf).sum() >= 4:
            rows["confirmed_auc_old"], rows["confirmed_auc_new"] = roc_auc(y_conf, r_old[ci]), roc_auc(y_conf, r_new[ci])
        summary["retrain"] = rows
        print(json.dumps(rows, indent=2))
        print("Read this honestly: untouched-row AUC must not drop by more than the pre-declared 0.01 tolerance (E25); the confirmed-compound AUC has n of "
              f"{len(conf)} and is descriptive. Do not compare against old HTS labels on the tested rows.")
        dev[["cid"]].assign(score_C2_corrected=s_new).to_csv(R / "hts_dev_oof_scores_corrected.csv", index=False)

    df.to_csv(R / "counterscreen_verdicts.csv", index=False)
    (R / "counterscreen_summary_results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("Saved reports/counterscreen_verdicts.csv, counterscreen_summary_results.json, data/processed/hts_labels_corrected.csv")


if __name__ == "__main__":
    main()
