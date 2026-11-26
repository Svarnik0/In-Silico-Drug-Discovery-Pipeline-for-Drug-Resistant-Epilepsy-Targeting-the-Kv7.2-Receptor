#!/usr/bin/env python
"""
Audit of the E37 nuisance-alert patterns against the measured data (descriptive; rules declared before the run, nothing is changed by this script).

For every HTS positive in reports/evidence_ranked_actives.csv (793) it computes the alerts (chemotype_summary.alerts) and, per alert, compares carriers with non-carriers on
  - cross-activity (active in AID 1511 or 2648 = likely KCNQ-independent flux enhancer),
  - W236L-active share, patch-clamp-active share (direct evidence).
Declared reading per alert (Fisher exact test, two-sided, Bonferroni over the number of alerts tested; alerts with < 10 carriers are 'too few to judge'):
  SUPPORTED   carriers have a higher cross-active rate than non-carriers, corrected p < 0.05      -> alert is empirically linked to the artefact; keep as a reason to doubt a reference
  UNSUPPORTED no such link (or lower rate)                                                          -> prior-only alert; over-flagging risk; should not by itself remove a reference
Also lists, for chemist review, the alert carriers that are patch-clamp active (direct evidence) with their alerts and 3 example structures per alert.
Outputs: reports/alert_audit.csv (per alert), reports/alert_audit_patchclamp_active.csv. Usage: python scripts/alert_audit.py
"""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from chemotype_summary import alerts
from common import DIRS, ensure_directories

ensure_directories()
R = DIRS["reports"]
t = pd.read_csv(R / "evidence_ranked_actives.csv")
t["alerts"] = [alerts(s) for s in t["smiles"]]
t["cross"] = t["act_1511"].fillna(False).astype(bool) | t["act_2648"].fillna(False).astype(bool)
t["w_act"] = t["w236"].eq("active")
t["pc_act"] = t["pc"].eq("active")
names = sorted({a for al in t["alerts"] for a in al})
rows = []
for a in names:
    has = t["alerts"].map(lambda al: a in al)
    n1, n0 = int(has.sum()), int((~has).sum())
    c1, c0 = int(t.loc[has, "cross"].sum()), int(t.loc[~has, "cross"].sum())
    odds, p = fisher_exact([[c1, n1 - c1], [c0, n0 - c0]]) if n1 >= 10 else (np.nan, np.nan)
    rows.append({"alert": a, "carriers": n1, "cross_rate_carriers": round(c1 / max(n1, 1), 3), "cross_rate_others": round(c0 / max(n0, 1), 3), "odds_ratio": round(odds, 2) if odds == odds else np.nan,
                 "p": p, "w236_active_carriers": int(t.loc[has, "w_act"].sum()), "patchclamp_active_carriers": int(t.loc[has, "pc_act"].sum())})
s = pd.DataFrame(rows)
k = int(s["p"].notna().sum())
s["p_bonf"] = (s["p"] * max(k, 1)).clip(upper=1).round(4)
s["reading"] = ["too few to judge" if pd.isna(p) else ("SUPPORTED" if (pb < 0.05 and cr > co) else "UNSUPPORTED")
                for p, pb, cr, co in zip(s["p"], s["p_bonf"], s["cross_rate_carriers"], s["cross_rate_others"])]
s = s.sort_values("carriers", ascending=False)
s.to_csv(R / "alert_audit.csv", index=False)
print(f"{len(t)} positives; with >= 1 alert: {int((t['alerts'].map(len) > 0).sum())}; baseline cross-active rate {t['cross'].mean():.3f}")
print(s.drop(columns=["p"]).to_string(index=False))
pc = t[t["pc_act"]][["cid", "smiles", "w236", "cross", "alerts"]].copy()
pc["alerts"] = pc["alerts"].map(", ".join)
pc.to_csv(R / "alert_audit_patchclamp_active.csv", index=False)
print(f"\nPatch-clamp-active positives ({len(pc)}): with an alert {int((pc['alerts'] != '').sum())}")
print(pc.to_string(index=False, max_colwidth=60))
print("\nExamples (3 per alert) for chemist review:")
for a in names:
    ex = t[t["alerts"].map(lambda al: a in al)].head(3)
    for smi in ex["smiles"]:
        print(f"  {a:22s} {smi}")
