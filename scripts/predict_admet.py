#!/usr/bin/env python
"""
Phase 3 steps 3.2 (BBB) and 3.6 (CYP): apply the trained models, validate them on the reference drugs, and add the columns to a compound table.

  python scripts/predict_admet.py --validate            validation on the 26 anti-seizure drugs (BBB recall gate) and the CYP spot check
  python scripts/predict_admet.py --library FILE.csv --smiles-col smiles [--out reports/library_admet.csv]
Add --admet-ai to also run the ADMET-AI package as an extra BBB/CYP predictor (pip install admet-ai; it was trained on the same TDC data, so it is
NOT independent of the models trained here; its numbers are shown side by side, never merged into one score).

BBB: three predictors - own model, ADMET-AI (optional), simple rule (TPSA<=90, MW<=450, HBD<=3, no acid). Column bbb_votes = how many say BBB+.
CYP: probability of inhibition per isoform; cyp_n_inhib = isoforms with p >= 0.5. Inhibition only - induction (carbamazepine, phenytoin,
phenobarbital) is not modelled and is a known blind spot.
Caution column per task: far_<task> = True if the compound's max Tanimoto to the training set is < 0.40. This is a flag, not a filter.
A task that failed its gate in train_admet.py is skipped.
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from admet_common import (ASD_BBB_RECALL_GATE, ASD_CYP_NOTES, CALL_P, CYP_PANEL, CYP_SPOT_GATE, FAR_SIM, TASKS, bbb_rule, featurize, max_tanimoto,
                          std_mol, tree_matrix)
from common import PROJECT_DIR


def load_models(tasks):
    out = {}
    for t in tasks:
        p = PROJECT_DIR / "models" / "admet" / f"{t}.joblib"
        if not p.exists():
            print(f"{t}: no trained model ({p.name} missing) - skipped")
            continue
        d = joblib.load(p)
        if not d["passed"]:
            print(f"{t}: FAILED its CV gate in training (AUC {d['cv_auc']:.3f}) - not used")
            continue
        out[t] = d
    return out


def admet_ai_predict(smiles):
    try:
        from admet_ai import ADMETModel
    except ImportError:
        print("admet-ai not installed (pip install admet-ai): continuing without it")
        return None
    preds = ADMETModel().predict(smiles=list(smiles))
    return preds.reset_index(drop=True)


def predict_table(df, smiles_col, models, use_ai):
    mols = [std_mol(s) for s in df[smiles_col]]
    ok = np.array([m is not None for m in mols])
    out = df.copy().reset_index(drop=True)
    good = [m for m in mols if m is not None]
    counts, desc, bits = featurize(good)
    for t, d in models.items():
        X = tree_matrix(counts, desc, d["keep"])
        p = np.full(len(out), np.nan)
        s = np.full(len(out), np.nan)
        p[ok] = d["model"].predict_proba(X)[:, 1]
        s[ok] = max_tanimoto(bits, d["train_bits"])
        col = "bbb_own_p" if t == "BBB" else f"{t.lower()}_p"
        out[col] = np.round(p, 3)
        out[f"far_{t}"] = np.where(ok, s < FAR_SIM, True)
    rule = np.array([bbb_rule(m) if m is not None else False for m in mols])
    out["bbb_rule"] = rule
    votes = rule.astype(int)
    n_pred = np.ones(len(out), dtype=int)
    if "BBB" in models:
        votes = votes + (out["bbb_own_p"].fillna(0) >= CALL_P).astype(int).to_numpy()
        n_pred = n_pred + 1
    if use_ai:
        ai = admet_ai_predict(out[smiles_col])
        if ai is not None:
            for t in models:
                c = f"{TASKS[t]}"
                if c in ai.columns:
                    out[("bbb_admetai_p" if t == "BBB" else f"{t.lower()}_admetai_p")] = ai[c].round(3)
            if "BBB_Martins" in ai.columns:
                votes = votes + (ai["BBB_Martins"] >= CALL_P).astype(int).to_numpy()
                n_pred = n_pred + 1
    out["bbb_votes"] = [f"{v}/{n}" for v, n in zip(votes, n_pred)]
    cyp_cols = [c for c in out.columns if c.startswith("cyp") and c.endswith("_p") and "admetai" not in c]
    if cyp_cols:
        out["cyp_n_inhib"] = (out[cyp_cols] >= CALL_P).sum(axis=1)
    return out


def validate(models, asd_path, use_ai):
    asd = pd.read_csv(asd_path)
    res = predict_table(asd, "smiles", models, use_ai)
    print("\n== BBB on the 26 anti-seizure drugs (all are brain-penetrant by definition) ==")
    rec = {"rule": float(res["bbb_rule"].mean())}
    miss = {"rule": list(res.loc[~res["bbb_rule"], "name"])}
    if "BBB" in models:
        called = res["bbb_own_p"] >= CALL_P
        rec["own model"], miss["own model"] = float(called.mean()), list(res.loc[~called, "name"])
    if "bbb_admetai_p" in res:
        called = res["bbb_admetai_p"] >= CALL_P
        rec["ADMET-AI"], miss["ADMET-AI"] = float(called.mean()), list(res.loc[~called, "name"])
    for k, v in rec.items():
        print(f"  {k:10s} recall {100 * v:5.1f} % (gate {100 * ASD_BBB_RECALL_GATE:.0f} %) -> {'PASS' if v >= ASD_BBB_RECALL_GATE else 'FAIL'}   missed: {', '.join(miss[k]) or '-'}")
    print("  Note: gabapentin, pregabalin and vigabatrin cross by the LAT1 transporter; a structure-only model missing them is expected, not hidden.")
    if "bbb_admetai_p" in res:
        print("  ADMET-AI was trained on data that probably contains these drugs, so its recall is not a clean test.")
    cols = ["name", "bbb_votes"] + [c for c in res.columns if c in ("bbb_own_p", "bbb_admetai_p")]
    print(res[cols].to_string(index=False))

    cyp = [t for t in models if t.startswith("CYP")]
    if cyp:
        print("\n== CYP inhibition spot check (5 classic inhibitors, removed from training) ==")
        pan = predict_table(CYP_PANEL, "smiles", models, False)
        hit = 0
        for r in pan.itertuples():
            col = f"{r.isoform.lower()}_p"
            if r.isoform in models:
                p = getattr(r, col)
                hit += p >= CALL_P
                print(f"  {r.name:15s} {r.isoform:8s} p = {p:.2f} {'called inhibitor' if p >= CALL_P else 'MISSED'}")
        n_tested = int(sum(r.isoform in models for r in pan.itertuples()))
        need = min(CYP_SPOT_GATE, n_tested)
        print(f"  {int(hit)}/{n_tested} called (gate {need}) -> {'PASS' if hit >= need else 'FAIL'}")
        print("\n== Anti-seizure drugs: model CYP inhibition vs literature notes (notes are from memory, verify before citing; no gate) ==")
        show = res[["name"] + [f"{t.lower()}_p" for t in cyp]].copy()
        show["literature_note"] = show["name"].map(ASD_CYP_NOTES).fillna("")
        print(show.to_string(index=False))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--library")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--out", default=str(PROJECT_DIR / "reports" / "library_admet.csv"))
    ap.add_argument("--admet-ai", action="store_true")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--asd", default=str(PROJECT_DIR / "data" / "reference" / "asd_reference.csv"))
    a = ap.parse_args()
    models = load_models(a.tasks)
    if a.validate:
        validate(models, a.asd, a.admet_ai)
    if a.library:
        lib = pd.read_csv(a.library)
        res = predict_table(lib, a.smiles_col, models, a.admet_ai)
        res.to_csv(a.out, index=False)
        print(f"Saved {a.out} ({len(res)} rows). BBB: {res['bbb_votes'].value_counts().to_dict()}")
        print("These are flags with validated cut-offs, not exclusions; check far_* columns before trusting a call.")
    if not a.validate and not a.library:
        ap.print_help()


if __name__ == "__main__":
    main()
