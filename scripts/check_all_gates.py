#!/usr/bin/env python
"""
Status of EVERY gate in docs/gates.md, computed from the files on disk (read-only; nothing is modified except the two
report files it writes). Re-run it after any step to see what has passed, failed, or not been run.

Status vocabulary
  PASS / FAIL                 evaluated on the full intended data
  PILOT-PASS / PILOT-FAIL     evaluated on a subset of folds only (docking so far covers the dev folds)
  DEV-ONLY                    model-level result on the dev folds: exploratory, never final
  NOT RUN / NOT EVALUABLE     artifact missing, or not enough data to evaluate
  PARTIAL / DOC / MANUAL      recorded but not fully automatic
  IN FORCE                    a protocol rule that is currently being respected

Tracks
  biology   Phase 1 gates (target is expressed and genetically supported).
  HTS       the CURRENT modelling track: H.1-H.3, split freeze, dev result, candidate freeze, locked gates P.1-P.5, post hoc P.5 diagnostic.
  archived  ChEMBL benchmark + docking gates (2.x, M.x). Closed: docking and descriptor models did not generalise (see experiment_log E8-E13).
            They are still reported so the record stays complete, but nothing new is expected from them.
  later     Phase 3 and 4 placeholders.

Gates checked
  Phase 1 : 1.1 detectable  1.2 no loss  1.3 efflux context  1.4 genetics
  Phase 2 : 2.0 integrity  2.1 redocking  2.2 enrichment  2.3 beats baseline  2.4 pocket assignment  2.5 fold balance
            2.6 leakage  2.7 decoy quality  2.8 uncertainty  2.9 site-specific  2.10 reproducibility  2.11 real inactives
            2.12 locked-fold protocol  2.13 pose-analysis verdicts  2.14 receptor admission
  Model   : benchmark-bias verdicts and the chosen model's dev-fold 2.2 / 2.3 (from reports/bias_checks/bias_summary.json)
  Later   : 3.1 efflux/BBB validation  4.1 MD stability

Usage: python scripts/check_all_gates.py [--site pore_7CR2] [--run-bias]   (--run-bias reruns the archived ChEMBL bias checks; normally not needed)
Outputs: reports/gate_status.md and reports/gate_status.csv
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import DIRS, PROJECT_DIR, sha256_file

R, P = DIRS["reports"], DIRS["processed"]
DEFAULT_PAIRS = [("pore_7CR2", "retigabine"), ("vsd_7CR1", "ztz240")]


def jload(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def need(path):
    if not Path(path).exists():
        raise FileNotFoundError(Path(path).name)
    return Path(path)


# ----------------------------------------------------------------------------- Phase 1
def g1_1(_):
    notes, ok_all = [], True
    for series in ("GSE134697", "GSE127871"):
        t = pd.read_csv(need(R / f"expression_{series}_panel_summary.csv"))
        kv = t[t.gene.isin(["KCNQ2", "KCNQ3"])]
        if series == "GSE134697":
            kv = kv[kv.group.isin(["epilepsy_hippocampus", "epilepsy_neocortex"])]
        ok = len(kv) > 0 and bool(kv["above_TBP"].astype(str).str.lower().eq("true").all())
        ok_all &= ok
        col = next(c for c in kv.columns if c.startswith("mean_") and ("TPM" in c or "CPM" in c))
        notes.append(f"{series}: {'all groups above TBP' if ok else 'some group NOT above TBP'} (KCNQ2 {kv[kv.gene == 'KCNQ2'][col].min():.1f}-{kv[kv.gene == 'KCNQ2'][col].max():.1f})")
    return ("PASS" if ok_all else "FAIL"), "; ".join(notes)


def g1_2(_):
    t = pd.read_csv(need(R / "expression_GSE134697_compare_epilepsy_neocortex_vs_control_neocortex.csv"))
    kv = t[t.gene.isin(["KCNQ2", "KCNQ3"])].set_index("gene")["log2FC_mean_diff"]
    ok = bool((kv > -1).all())
    return ("PASS (weak: 2 controls, confounded)" if ok else "FAIL"), "log2FC vs control neocortex: " + ", ".join(f"{g} {v:+.2f}" for g, v in kv.items())


def g1_3(_):
    parts = []
    for series in ("GSE134697", "GSE127871"):
        t = pd.read_csv(need(R / f"expression_{series}_panel_per_sample.csv"))
        wide = t.pivot_table(index="sample", columns="gene", values="expr")
        rho = spearmanr(wide["ABCB1"], wide["CLDN5"]).statistic
        parts.append(f"{series} ABCB1-CLDN5 rho {rho:.2f}")
    return "DONE", "; ".join(parts)


def g1_4(_):
    text = need(PROJECT_DIR / "docs" / "phase1_results.md").read_text(encoding="utf-8")
    return ("DONE" if "Genetic evidence" in text else "NOT RUN"), "genetic evidence documented in docs/phase1_results.md (manual gate)"


# ----------------------------------------------------------------------------- Phase 2
def g2_0(_):
    t = pd.read_csv(need(R / "receptor_checks.csv"))
    ok = bool((t.verdict == "PASS").all())
    return ("PASS" if ok else "FAIL"), "; ".join(f"{r.site}: {r.verdict}" for r in t.itertuples())


def redocking_table():
    frames = [pd.read_csv(f) for f in sorted(R.glob("redocking_results*.csv"))]
    if not frames:
        raise FileNotFoundError("redocking_results*.csv")
    t = pd.concat(frames, ignore_index=True)
    t = t[(t["native"].astype(str).str.lower() == "true") & (t["status"] == "ok")]
    return t.drop_duplicates(["site", "ligand", "seed"], keep="last")


def g2_1(_):
    t = redocking_table()
    rows = []
    for (site, lig), g in t.groupby(["site", "ligand"]):
        need_n = max(1, math.ceil(2 * len(g) / 3))
        passing = int((g["best_top3_rmsd"] <= 3.0).sum())
        rows.append((site, lig, passing, len(g), need_n, passing >= need_n, g["best_top3_rmsd"].min()))
    defaults = [r for r in rows if (r[0], r[1]) in DEFAULT_PAIRS]
    ok = len(defaults) == len(DEFAULT_PAIRS) and all(r[5] for r in defaults)
    detail = "; ".join(f"{s}/{l}: {p}/{n} seeds pass (best {b:.2f} A)" for s, l, p, n, _, _, b in rows)
    return ("PASS" if ok else "FAIL"), detail


def eval_json(site):
    return jload(need(R / f"docking_eval_{site}.json"))


def g2_2(a):
    e = eval_json(a.site)
    d = e["decoys"]["docking"]
    ok = d["auc"] >= 0.70 and d["ef1"] >= 3
    tag = "PILOT-" if e.get("pilot") else ""
    return tag + ("PASS" if ok else "FAIL"), f"folds {e.get('folds')}: AUC {d['auc']:.3f} [{d['auc_ci95'][0]:.3f}, {d['auc_ci95'][1]:.3f}], EF1% {d['ef1']:.1f}"


def g2_3(a):
    e = eval_json(a.site)
    parts, oks = [], []
    for key in ("decoys", "real_negatives"):
        s = e[key]
        if "note" in s:
            parts.append(f"{key}: not evaluated")
            oks.append(None)
            continue
        dd = s["auc_difference_docking_minus_baseline"]
        oks.append(dd["ci95"][0] > 0)
        parts.append(f"{key}: {dd['value']:+.3f} [{dd['ci95'][0]:+.3f}, {dd['ci95'][1]:+.3f}]")
    if None in oks:
        return "NOT EVALUABLE", "; ".join(parts)
    tag = "PILOT-" if e.get("pilot") else ""
    return tag + ("PASS" if all(oks) else "FAIL"), "docking minus baseline AUC, " + "; ".join(parts)


def g2_8(a):
    e = eval_json(a.site)
    d = e["decoys"]["docking"]
    ok = d["auc_ci95"][0] > 0.5 and d["auc_permutation_p"] < 0.01
    tag = "PILOT-" if e.get("pilot") else ""
    return tag + ("PASS" if ok else "FAIL"), f"docking AUC lower bound {d['auc_ci95'][0]:.3f}, label-shuffle p {d['auc_permutation_p']:.4f}; baseline CIs are in baseline_metrics*.json"


def g2_5(_):
    b = pd.read_csv(need(P / "kv7_benchmark_compounds.csv"))
    counts = b[b["class"] == "opener_potent"].groupby("fold").size()
    ratio = counts.max() / counts.min()
    return ("PASS" if ratio <= 2 else "FAIL"), f"potent actives per fold {counts.to_dict()} (max/min {ratio:.2f})"


def g2_6(_):
    m = jload(need(R / "baseline_metrics_uncapped.json"))
    lo = m["leakage_overall"]
    worst = max(r["fraction_ge_0.7"] for r in m["leakage_per_fold"])
    return ("PASS" if str(m["gate_2_6_leakage"]).startswith("PASS") else "FAIL"), f"{lo['fraction_ge_0.7']:.1%} of test actives >= 0.7 similar to a training active (worst fold {worst:.1%}; limit 10%)"


def g2_7(_):
    parts, ok = [], True
    for tag in ("", "_uncapped"):
        q = jload(need(R / f"decoy_quality{tag}.json"))
        ok &= q["overall"] == "PASS"
        parts.append(f"{tag or 'capped'}: {q['overall']}")
    return ("PASS" if ok else "FAIL"), "; ".join(parts)


def g2_9(_):
    b = pd.read_csv(need(P / "kv7_benchmark_compounds.csv"))
    if "site_hint" not in b:
        return "NOT RUN", "site_hint column missing; rerun build_benchmark.py"
    counts = b[b["class"] == "opener_potent"]["site_hint"].value_counts().to_dict()
    return ("NOT EVALUABLE" if counts.get("vsd-like", 0) < 10 else "NOT RUN"), f"potent actives by site hint {counts}: a voltage-sensor subset cannot be built from similarity"


def g2_10(_):
    found = {"ChEMBL release": (PROJECT_DIR / "data/raw/chembl/chembl_download_manifest.json").exists(),
             "PDB checksums": (PROJECT_DIR / "data/raw/pdb/download_manifest.csv").exists(),
             "GEO checksums": (PROJECT_DIR / "data/raw/geo/geo_download_manifest.csv").exists()}
    return ("PARTIAL" if all(found.values()) else "NOT RUN"), "provenance recorded: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in found.items()) + "; a clean-run rebuild is not verified automatically"


def g2_11(_):
    b = pd.read_csv(need(P / "kv7_benchmark_compounds.csv"))
    n = int((b["class"] == "opener_inactive").sum())
    return ("PASS" if n > 0 else "FAIL"), f"{n} opener_inactive compounds in the benchmark; real negatives total {int(b['class'].isin(['opener_weak', 'opener_inactive', 'blocker']).sum())}"


def g2_12(a):
    log = R / "test_fold_access.log"
    docked = "unknown"
    for name in (f"{a.site}_scores.csv", f"{a.site}_scores_backup.csv"):
        f = DIRS["docking_results"] / name
        if f.exists():
            docked = sorted(pd.read_csv(f)["fold"].unique().tolist())
            break
    if log.exists() and log.read_text().strip():
        return "LOCKED FOLDS ACCESSED", f"{len(log.read_text().strip().splitlines())} access(es) logged in test_fold_access.log"
    return "IN FORCE", f"no locked-fold access logged; folds with docking results: {docked}"


def g2_13(a):
    j = jload(need(R / f"pose_analysis_{a.site}.json"))
    parts = {k: v["verdict"] for k, v in j["targets"].items()}
    parts["site-occupancy"] = j["occupancy"]["verdict"]
    return "DEV-ONLY", "pre-declared verdicts on folds " + str(j["folds"]) + ": " + ", ".join(f"{k} {v}" for k, v in parts.items())


def g2_14(_):
    t = redocking_table()
    rows = []
    for (site, lig), g in t.groupby(["site", "ligand"]):
        passed = (g["best_top3_rmsd"] <= 3.0).sum() >= max(1, math.ceil(2 * len(g) / 3))
        rows.append(f"{site}: {'passes 2.1' if passed else 'fails 2.1 (not admitted)'}")
    return "INFO", "; ".join(rows) + ". Admission also needs a paired AUC gain over 7CR2 alone (dev, then locked folds)."


# ----------------------------------------------------------------------------- HTS track
def h_1(_):
    need(P / "pubchem_hts_compounds.csv")
    return "DONE", "assay metadata verified (AID 2239 primary, 2287 confirmatory, 2603 only 56 compounds so dropped, 2558 W236L patch clamp)"


def _hts_verdict(prefix):
    v = jload(need(R / "hts_evaluation.json"))["verdicts"]
    key = next(k for k in v if k.startswith(prefix))
    return bool(v[key]), jload(R / "hts_evaluation.json")


def h_2(_):
    ok, e = _hts_verdict("H.2")
    m = e["main"]["models"]["M2_all"]
    return ("PASS" if ok else "FAIL"), f"ChEMBL-trained descriptor model M2_all on HTS: AUC {m['auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] (needs > 0.55 and CI lower > 0.5)"


def h_3(_):
    ok, e = _hts_verdict("H.3")
    d = e["main"]["paired"]["M2_all minus A_full"]
    return ("PASS" if ok else "FAIL"), f"M2_all minus similarity baseline A_full: {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def hts_split(_):
    text = (Path(__file__).parent / "locked_hts_test.py").read_text(encoding="utf-8")
    frozen = re.search(r'FROZEN_SPLIT_SHA\s*=\s*"([0-9a-f]{64})"', text).group(1)
    now = sha256_file(need(P / "hts_split.csv"))
    rep_ = jload(need(R / "hts_split_report.json"))
    ok = now == frozen
    return ("PASS" if ok else "FAIL"), f"split file {'matches' if ok else 'DIFFERS FROM'} the frozen sha256 {frozen[:12]}...; {rep_.get('n_positives')} positives, {rep_.get('n_negatives')} negatives"


def hts_dev(_):
    t = pd.read_csv(need(R / "hts_dev_results.csv")).set_index("model")
    parts = [f"{m} {t.loc[m, 'auc_mean']:.3f}" for m in ("NN", "D15", "C1", "C2", "C3", "V1", "V2") if m in t.index]
    return "DEV-ONLY", "mean fold AUC (leave-one-fold-out): " + ", ".join(parts) + "; dev results are never final"


def hts_freeze(_):
    c = jload(need(R / "hts_final_candidate.json"))
    done = (R / "hts_locked_done.json").exists()
    return ("DONE" if done else "READY"), f"candidate {c['candidate']} {c['params']}; locked test {'already run (marker present)' if done else 'not yet run'}"


def _locked():
    return jload(need(R / "hts_locked_results.json"))


def _p(prefix):
    def fn(_):
        r = _locked()
        gate = next(k for k in r["gates"] if k.startswith(prefix))
        kind = r["candidate"]
        m, nov = r["models"][kind], r["strata"]["novel"]
        detail = {"P.1": f"{kind} AUC {m['auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]; novel stratum {nov['auc']:.3f} [{nov['ci95'][0]:.3f}, {nov['ci95'][1]:.3f}]",
                  "P.2": "; ".join(f"{k} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in r["paired"].items() if k.endswith("NN")),
                  "P.3": f"reweighted AP {m['ap_weighted']:.4f} vs 3 x prevalence {3 * r['prevalence']:.4f}",
                  "P.4": f"AUC without PAINS {r['no_pains_auc']:.3f} vs full {m['auc']:.3f}",
                  "P.5": f"one shuffled model: AUC {r['models']['shuffled']['auc']:.3f} [{r['models']['shuffled']['ci95'][0]:.3f}, {r['models']['shuffled']['ci95'][1]:.3f}]"}[prefix]
        return ("PASS" if r["gates"][gate] else "FAIL"), detail
    return fn


def p5_diag(_):
    d = jload(need(R / "hts_p5_diagnostic.json"))["summary"]
    return "POST HOC INFO", (f"{d['n_seeds']} shuffled models: mean AUC {d['mean_auc']:.3f}, sd {d['sd_auc']:.3f}, range [{d['min_auc']:.3f}, {d['max_auc']:.3f}]; "
                             f"post hoc P.5b (mean within 0.03 of 0.5) {'PASS' if d['post_hoc_P5b_mean_within_0.03_of_0.5'] else 'FAIL'}. The recorded P.5 verdict is unchanged")


def hts_access(_):
    log = R / "test_fold_access.log"
    n = sum("HTS locked" in line for line in log.read_text().splitlines()) if log.exists() else 0
    return "INFO", f"{n} access(es) to the HTS locked rows logged (the single test plus any post hoc diagnostics)"


# ----------------------------------------------------------------------------- model level (archived ChEMBL track)
def bias_summary():
    return jload(need(R / "bias_checks" / "bias_summary.json"))


def m_bias(_):
    s = bias_summary()
    v = s["verdicts"]
    return ("SUSPECT" if s["overall_suspect"] else "NO FLAG"), "; ".join(f"{k}: {x}" for k, x in v.items())


def m_22(_):
    s = bias_summary()
    m = s["chosen_metrics"]
    ok = m["pooled_auc"] >= 0.70 and m["ef1"] >= 3
    return "DEV-ONLY " + ("PASS" if ok else "FAIL"), f"{s['selection']['chosen_by_rule']}: AUC {m['pooled_auc']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}], EF1% {m['ef1']:.1f}; about {s['selection']['chosen_auc'] - s['selection']['optimism_allowance']:.3f} after the selection allowance"


def m_23(_):
    s = bias_summary()["chosen_vs_baseline"]
    d, r = s["decoys"], s["real_negatives"]
    parts = [f"decoys {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]", f"real negatives {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"]
    if any(np.isnan(x) for x in r):
        return "NOT EVALUABLE", "; ".join(parts)
    return "DEV-ONLY " + ("PASS" if d[1] > 0 and r[1] > 0 else "FAIL"), "chosen model minus similarity baseline: " + "; ".join(parts)


def m_ready(_):
    text = (PROJECT_DIR / "docs" / "experiment_log.md").read_text(encoding="utf-8") if (PROJECT_DIR / "docs" / "experiment_log.md").exists() else ""
    frozen = "Frozen plan" in text
    return ("READY" if frozen else "NOT READY"), "frozen plan recorded in experiment_log.md: " + ("yes" if frozen else "NO") + "; final gates 2.2/2.3 also need docking of folds 0-2 and the real-negative comparison on all folds"


GATES = [  # (id, track, title, function)
    ("1.1", "biology", "KCNQ2/3 detectable (above TBP) in hippocampus and neocortex", g1_1),
    ("1.2", "biology", "No >2-fold loss of KCNQ2/3 in epilepsy tissue", g1_2),
    ("1.3", "biology", "Efflux context documented", g1_3),
    ("1.4", "biology", "Genetic evidence documented", g1_4),
    ("H.1", "HTS", "PubChem assay metadata verified", h_1),
    ("H.2", "HTS", "ChEMBL-trained descriptor model has real signal on HTS", h_2),
    ("H.3", "HTS", "ChEMBL-trained model beats similarity on HTS", h_3),
    ("S.1", "HTS", "HTS split frozen (sha256 matches the log)", hts_split),
    ("S.2", "HTS", "HTS models on the dev folds (C1-C3, V1, V2)", hts_dev),
    ("S.3", "HTS", "Candidate frozen / locked test status", hts_freeze),
    ("P.1", "HTS", "Locked: AUC CI lower > 0.5 on all positives and on the novel stratum", _p("P.1")),
    ("P.2", "HTS", "Locked: beats nearest-neighbour similarity (paired CI)", _p("P.2")),
    ("P.3", "HTS", "Locked: reweighted AP >= 3 x prevalence", _p("P.3")),
    ("P.4", "HTS", "Locked: AUC without PAINS within 0.03", _p("P.4")),
    ("P.5", "HTS", "Locked: shuffled-label control includes 0.5 (as written)", _p("P.5")),
    ("P.5d", "HTS", "Post hoc: 20-seed shuffled-label diagnostic", p5_diag),
    ("L.1", "HTS", "Locked-row access log", hts_access),
    ("2.0", "archived", "Receptor integrity", g2_0),
    ("2.1", "archived", "Redocking (best-of-top-3 <= 3 A in 2 of 3 seeds)", g2_1),
    ("2.2", "archived", "Docking enrichment AUC >= 0.70 and EF1% >= 3 vs decoys", g2_2),
    ("2.3", "archived", "Docking beats the baseline (paired CI > 0 on decoys AND real negatives)", g2_3),
    ("2.4", "archived", "Pocket-assignment check (W236L / F168L / occlusion assays)", lambda a: ("NOT RUN", "no script; closed with the docking track")),
    ("2.5", "archived", "Fold balance (potent actives per fold within 2x)", g2_5),
    ("2.6", "archived", "Leakage (<= 10% of test actives >= 0.7 similar)", g2_6),
    ("2.7", "archived", "Decoy quality (|SMD| < 0.2, KS < 0.2)", g2_7),
    ("2.8", "archived", "Uncertainty (AUC CI > 0.5 and permutation p < 0.01)", g2_8),
    ("2.9", "archived", "Site-specific evaluation", g2_9),
    ("2.10", "archived", "Reproducibility / provenance", g2_10),
    ("2.11", "archived", "Real inactives used as a second negative set", g2_11),
    ("2.12", "archived", "Locked-fold protocol (ChEMBL folds 0-2 untouched)", g2_12),
    ("2.13", "archived", "Pose-analysis pre-declared verdicts", g2_13),
    ("2.14", "archived", "Receptor admission rule", g2_14),
    ("M.1", "archived", "Benchmark-bias checks (parity, ligand-only, matched, real negatives)", m_bias),
    ("M.2", "archived", "ChEMBL chosen model: enrichment (dev folds)", m_22),
    ("M.3", "archived", "ChEMBL chosen model: beats similarity baseline (dev folds)", m_23),
    ("M.4", "archived", "ChEMBL locked-fold test readiness (superseded by the HTS track)", m_ready),
    ("3.1", "later", "Efflux / BBB predictors validated", lambda a: ("NOT RUN", "Phase 3 not started")),
    ("4.1", "later", "MD stability of shortlisted candidates", lambda a: ("NOT RUN", "Phase 4 not started")),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", default="pore_7CR2")
    parser.add_argument("--run-bias", action="store_true", help="run scripts/chembl_track/bias_checks.py first (default arguments)")
    args = parser.parse_args()
    if args.run_bias:
        subprocess.run([sys.executable, str(Path(__file__).parent / "chembl_track" / "bias_checks.py")], check=False)

    rows = []
    for gid, track, title, fn in GATES:
        try:
            status, detail = fn(args)
        except FileNotFoundError as error:
            status, detail = "NOT RUN", f"missing {error}"
        except Exception as error:  # noqa: BLE001
            status, detail = "ERROR", f"{type(error).__name__}: {error}"
        rows.append({"gate": gid, "track": track, "title": title, "status": status, "detail": detail})
    table = pd.DataFrame(rows)
    table.to_csv(R / "gate_status.csv", index=False)

    width = max(len(s) for s in table.status)
    for track in ("biology", "HTS", "archived", "later"):
        print(f"\n--- {track.upper()} TRACK ---")
        print(f"{'gate':<5} {'status':<{width}}  title / detail")
        for r in (x for x in rows if x["track"] == track):
            print(f"{r['gate']:<5} {r['status']:<{width}}  {r['title']}\n{'':<{6 + width + 1}}{r['detail']}")

    def count(prefixes):
        return int(table.status.str.startswith(prefixes).sum())
    summary = (f"\nSummary: {count(('PASS', 'DONE'))} passed/done, {count(('FAIL',))} failed, {count(('PILOT-FAIL',))} pilot-failed, "
               f"{count(('PILOT-PASS',))} pilot-passed, {count(('DEV-ONLY',))} dev-only results, "
               f"{count(('NOT RUN', 'NOT EVALUABLE', 'NOT READY'))} not run / not evaluable, {count(('ERROR',))} errors. Counts mix tracks; read the HTS track first.")
    print(summary)
    lines = ["# Gate status (generated by scripts/check_all_gates.py)", "", "| gate | track | status | title | detail |", "|---|---|---|---|---|"]
    lines += [f"| {r['gate']} | {r['track']} | {r['status']} | {r['title']} | {r['detail']} |" for r in rows]
    lines += ["", summary.strip()]
    (R / "gate_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved reports/gate_status.md and reports/gate_status.csv")


if __name__ == "__main__":
    main()