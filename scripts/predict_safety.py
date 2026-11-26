#!/usr/bin/env python
"""
Phase 3 steps 3.3 (P-gp / BCRP interaction), 3.4 (hERG) and 3.5 (liver toxicity): apply the models trained by `train_admet.py --set safety`,
validate them on the pre-declared panels (E28) and add flag columns to a compound table.

  python scripts/predict_safety.py --validate
  python scripts/predict_safety.py --library reports/top_candidates.csv --smiles-col smiles [--out reports/library_safety.csv]

Models (each skipped if it failed its CV gate in training):
  PGP    P-gp inhibitor model (TDC Pgp_Broccatelli)          - an INHIBITOR model, not a substrate model
  ABCB1  ChEMBL P-gp IC50 <= 10 uM model                      - interaction proxy
  ABCG2  ChEMBL BCRP IC50 <= 10 uM model                      - interaction proxy
  HERG   hERG blocker model (TDC hERG_Karim)
  DILI   drug-induced liver injury model (TDC DILI, ~475 drugs)
Declared checks:
  HERG   >= 4 of 5 known blockers (terfenadine, astemizole, cisapride, dofetilide, haloperidol) called (p >= 0.5).
  DILI   mean probability of the 3 anti-seizure drugs with known hepatotoxicity (valproic acid, felbamate, carbamazepine; removed from training)
         must exceed the mean of the other 23 anti-seizure drugs.
  Efflux panels (11 P-gp, 9 BCRP compounds) are smaller than 15, so they are REPORTED (AUC and calls), never called pass or fail.
Library columns: <task>_p, <task>_flag (p >= 0.5), far_<task> (max Tanimoto to training < 0.40), efflux_votes (how many of PGP/ABCB1/ABCG2 flag).
All columns are flags for a human to read, not exclusions.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from admet_common import (CALL_P, DILI_ASD_POSITIVE, FAR_SIM, HERG_BLOCKER_GATE, HERG_PANEL, BCRP_PANEL, PGP_PANEL, SAFETY_TASKS, featurize,
                          max_tanimoto, std_mol, tree_matrix)
from common import PROJECT_DIR
from predict_admet import load_models

EFFLUX = ["PGP", "ABCB1", "ABCG2"]


def score(df, smiles_col, models):
    mols = [std_mol(s) for s in df[smiles_col]]
    ok = np.array([m is not None for m in mols])
    out = df.copy().reset_index(drop=True)
    counts, desc, bits = featurize([m for m in mols if m is not None])
    for t, d in models.items():
        X = tree_matrix(counts, desc, d["keep"])
        p, s = np.full(len(out), np.nan), np.full(len(out), np.nan)
        p[ok] = d["model"].predict_proba(X)[:, 1]
        s[ok] = max_tanimoto(bits, d["train_bits"])
        out[f"{t.lower()}_p"] = np.round(p, 3)
        out[f"{t.lower()}_flag"] = p >= CALL_P
        out[f"far_{t}"] = np.where(ok, s < FAR_SIM, True)
    ef = [t for t in EFFLUX if t in models]
    if ef:
        out["efflux_votes"] = [f"{int(n)}/{len(ef)}" for n in sum(out[f"{t.lower()}_flag"].astype(int) for t in ef)]
    return out


def panel_report(title, panel, scored, cols):
    print(f"\n== {title} (n = {len(panel)}; below 15 -> reported, not judged) ==")
    for c in cols:
        y = panel["label"].to_numpy()
        auc = roc_auc_score(y, scored[c]) if len(set(y)) == 2 else float("nan")
        print(f"  {c:9s} AUC {auc:.2f}")
    show = pd.concat([panel[["name", "kind"]], scored[cols]], axis=1)
    print(show.to_string(index=False))


def validate(models, asd_path):
    asd = pd.read_csv(asd_path)
    for t, pan, cols in (("P-gp panel", PGP_PANEL, ["pgp_p", "abcb1_p"]), ("BCRP panel", BCRP_PANEL, ["abcg2_p"])):
        have = [c for c in cols if c.split("_")[0].upper() in models]
        if have:
            panel_report(t + ": known substrates/inhibitors (1) vs passive (0)", pan, score(pan, "smiles", models), have)
        else:
            print(f"\n{t}: no usable model")
    if "HERG" in models:
        r = score(HERG_PANEL, "smiles", models)
        n = int((r["herg_p"] >= CALL_P).sum())
        print("\n== hERG: 5 known blockers (removed from training) ==")
        print(r[["name", "herg_p"]].to_string(index=False))
        print(f"  {n}/5 called (gate {HERG_BLOCKER_GATE}) -> {'PASS' if n >= HERG_BLOCKER_GATE else 'FAIL'}")
        a = score(asd, "smiles", models)
        print(f"  Anti-seizure drugs called hERG blocker: {int((a['herg_p'] >= CALL_P).sum())}/26 (report only; ASDs are not guaranteed hERG-clean): "
              f"{', '.join(a.loc[a['herg_p'] >= CALL_P, 'name']) or '-'}")
    if "DILI" in models:
        a = score(asd, "smiles", models)
        pos = a["name"].isin(DILI_ASD_POSITIVE)
        mp, mo = a.loc[pos, "dili_p"].mean(), a.loc[~pos, "dili_p"].mean()
        print("\n== DILI: anti-seizure drugs with known hepatotoxicity vs the rest (all removed from training) ==")
        print(a[["name", "dili_p"]].assign(known_DILI=pos).to_string(index=False))
        print(f"  mean p, known-DILI drugs {mp:.2f} vs others {mo:.2f} -> {'PASS' if mp > mo else 'FAIL'}   (3 drugs: a very weak test)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--library")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--out", default=str(PROJECT_DIR / "reports" / "library_safety.csv"))
    ap.add_argument("--asd", default=str(PROJECT_DIR / "data" / "reference" / "asd_reference.csv"))
    a = ap.parse_args()
    models = load_models(list(SAFETY_TASKS))
    if not models:
        raise SystemExit("No safety model available: run fetch_admet_data.py --set safety, fetch_efflux_chembl.py, then train_admet.py --set safety.")
    if a.validate:
        validate(models, a.asd)
    if a.library:
        lib = pd.read_csv(a.library)
        res = score(lib, a.smiles_col, models)
        res.to_csv(a.out, index=False)
        flags = {t: int(res[f"{t.lower()}_flag"].sum()) for t in models}
        print(f"Saved {a.out} ({len(res)} rows). Flag counts: {flags}")
        if "efflux_votes" in res:
            print("efflux_votes:", res["efflux_votes"].value_counts().to_dict(), "(interaction proxies, not substrate calls)")
    if not a.validate and not a.library:
        ap.print_help()


if __name__ == "__main__":
    main()
