#!/usr/bin/env python
"""
Phase 3, practical filter 1: synthetic accessibility (SA score, Ertl & Schuffenhauer; 1 = easy, 10 = hard) plus structural-alert flags.
Declared in docs/experiment_log.md E26. SA cut-offs: <= 4.5 PASS, 4.5-6 CAUTION, > 6 FAIL. These are fixed BEFORE looking at the library;
the self-check below runs the same cut-offs on the 26 marketed anti-seizure drugs (data/reference/asd_reference.csv), which must be easy to make:
the check passes if >= 90 % of them are <= 4.5. If it fails, the cut-off is wrong for this chemistry and is not applied silently.

Usage: python scripts/practical_filters.py --selfcheck
       python scripts/practical_filters.py --library reports/scores_with_tier.csv --smiles-col smiles --out reports/library_practical.csv
(The score table written by report_scores_with_tier.py has no SMILES; join it to the structures first, or pass any CSV with a SMILES column.)
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd
from rdkit import Chem, RDConfig

from common import PROJECT_DIR
from rdkit.Chem import Descriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

SA_PASS, SA_FAIL = 4.5, 6.0
SELFCHECK_SHARE = 0.90


def _catalog(kind):
    p = FilterCatalogParams()
    p.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, kind))
    return FilterCatalog(p)


PAINS, BRENK = _catalog("PAINS"), _catalog("BRENK")


def annotate(smiles_list):
    rows = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            rows.append({"sa_score": float("nan"), "sa_class": "UNKNOWN", "pains": "", "brenk_n": float("nan"), "mw": float("nan")})
            continue
        sa = float(sascorer.calculateScore(m))
        cls = "PASS" if sa <= SA_PASS else ("CAUTION" if sa <= SA_FAIL else "FAIL")
        pains = ";".join(sorted({e.GetDescription() for e in PAINS.GetMatches(m)}))
        rows.append({"sa_score": round(sa, 2), "sa_class": cls, "pains": pains, "brenk_n": len(BRENK.GetMatches(m)), "mw": round(Descriptors.MolWt(m), 1)})
    return pd.DataFrame(rows)


def selfcheck(path):
    asd = pd.read_csv(path)
    out = pd.concat([asd[["name"]], annotate(asd["smiles"])], axis=1)
    print(out.to_string(index=False))
    share = float((out["sa_score"] <= SA_PASS).mean())
    print(f"\nShare of marketed anti-seizure drugs with SA <= {SA_PASS}: {100 * share:.0f} % (need >= {100 * SELFCHECK_SHARE:.0f} %) -> "
          f"{'PASS' if share >= SELFCHECK_SHARE else 'FAIL: the SA cut-off is not trusted for this chemistry'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--asd", default=str(PROJECT_DIR / "data" / "reference" / "asd_reference.csv"))
    ap.add_argument("--library")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--out", default=str(PROJECT_DIR / "reports" / "library_practical.csv"))
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck(a.asd)
    if a.library:
        lib = pd.read_csv(a.library)
        res = pd.concat([lib.reset_index(drop=True), annotate(lib[a.smiles_col])], axis=1)
        res.to_csv(a.out, index=False)
        print(res["sa_class"].value_counts().to_string())
        print(f"Saved {a.out}. SA and alerts are flags, not exclusions of known-active chemistry; availability is checked separately.")


if __name__ == "__main__":
    main()
