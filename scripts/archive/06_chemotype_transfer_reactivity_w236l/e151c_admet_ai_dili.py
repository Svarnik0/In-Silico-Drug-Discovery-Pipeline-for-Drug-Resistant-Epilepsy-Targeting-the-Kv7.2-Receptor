#!/usr/bin/env python
"""
E151 step C (declared in docs/experiment_log.md BEFORE it is run). STANDALONE, run in the 'admet' environment after step A:
    python scripts\\e151c_admet_ai_dili.py --drugs reports\\e151_dili_drugs.csv
Writes reports/e151_admet_ai_dili.csv (key, p = ADMET-AI DILI probability) for every drug of step A. No judgement here; step B evaluates.
(The work sits under the __main__ guard because ADMET-AI starts worker processes, which on Windows re-import this file.)
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drugs", default="reports/e151_dili_drugs.csv")
    ap.add_argument("--out", default="reports/e151_admet_ai_dili.csv")
    a = ap.parse_args()
    d = pd.read_csv(a.drugs)
    try:
        from admet_ai import ADMETModel
        pred = ADMETModel().predict(smiles=list(d["smiles"]))
    except Exception as e:  # noqa
        raise SystemExit(f"PREFLIGHT FAILED: {type(e).__name__}: {e}. Send this message; do not run further.")
    col = "DILI" if "DILI" in pred.columns else [c for c in pred.columns if "DILI" in c and "percentile" not in c][0]
    pd.DataFrame({"key": d["key"], "p": pred[col].to_numpy(float)}).to_csv(a.out, index=False)
    print(f"written {a.out} ({len(d)} drugs, column {col})")


if __name__ == "__main__":
    main()
