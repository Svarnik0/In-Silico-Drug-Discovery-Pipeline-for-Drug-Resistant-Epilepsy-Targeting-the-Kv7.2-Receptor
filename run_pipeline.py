#!/usr/bin/env python
"""
run_pipeline.py: the whole Kv7.2 pipeline as one modular, skippable driver (data -> models -> vendor table -> CRO design -> round 1 readout).

Run from the project root. Nothing runs unless it is selected AND not already done.

  python run_pipeline.py --status                 table of every step: DONE / TODO / BLOCKED / ONE-TIME and why (default if no other option)
  python run_pipeline.py --dry-run                print what a run would execute, run nothing
  python run_pipeline.py --run                    execute every TODO step in order (done steps are skipped)
  python run_pipeline.py --run --stages 4,5       only stages 4 and 5 (see STAGES below)
  python run_pipeline.py --run --only 5.1         exactly one step (skips the "already done" test only with --rerun)
  python run_pipeline.py --run --from 3.1 --to 5.1   a contiguous range
  python run_pipeline.py --run --skip 1.5,2.2     leave named steps out
  python run_pipeline.py --run --rerun 1.8 --reason "text"   rerun a step although its outputs exist (reason is written to the run log)
  python run_pipeline.py --list                   the steps, one line each

STAGES  0 setup | 1 benchmark + HTS data | 2 literature/patent pool | 3 pass-1 caches | 4 vendor library | 5 production fit | 6 CRO design + follow-up modules | 7 round 1 order sheet + lab readout

RULES (the same as the project's declared rules)
 * DONE = every output file/folder of the step exists. Done steps are skipped (a run on a finished project executes nothing).
 * ONE-TIME steps (frozen HTS split, locked test, declared experiments with a result file) are never executed by --run unless they are NOT done AND you pass --allow-one-time; a done one-time step can never be rerun from here (use the step's own --force-rescore with a logged reason by hand).
 * LONG steps (hours: 3.1, 3.2, 5.1) ask for confirmation, or need --yes when not interactive.
 * Steps that need an input only you have are BLOCKED until it exists / is given: hand-extracted tables (2.1), vendor catalogue (--catalogue FILE), reviewed ChEMBL assay template (1.3), lab results (--lab-results FILE). The driver never invents them.
 * A step whose required files are missing (and are not produced by an earlier selected step) is BLOCKED and the run stops there (--keep-going continues with the independent steps).
 * Failure of a step stops the run (--keep-going continues). Every run writes logs\\pipeline_<time>.log and reports\\pipeline_run_<time>.json (steps, status, seconds, return codes, reasons).
 * The wet-lab step and e229 'substitute' are not automated (use scripts\\run.py e229_round1_package substitute ...).
 * Production models, gates and ranking are never changed by this driver beyond what the individual declared scripts do.
Tested only with stub scripts in an isolated sandbox directory (selection, skip, one-time, blocking, failure, dry-run); the real scripts were not run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE / "scripts" / "run.py").exists():   # driver kept in the project root
    ROOT = HERE
    HERE = HERE / "scripts"
else:                                           # driver kept in scripts\
    ROOT = HERE.parent


@dataclass
class Step:
    id: str
    stage: int
    script: str                       # name understood by scripts\run.py ('' = manual check)
    args: list = field(default_factory=list)
    kind: str = "AUTO"                # AUTO | ONE_TIME | LONG | MANUAL | INPUT | LAB
    produces: list = field(default_factory=list)
    needs: list = field(default_factory=list)
    note: str = ""
    input_flag: str = ""              # name of the CLI option that supplies the user input
    workers: bool = False


MANUAL_TABLES = [
    "reports/e54_s4_parsed.csv", "reports/e54_s4_parsed_novel.csv", "reports/e112b_trainable.csv", "reports/e166_new_paper_compounds.csv",
    "reports/e171_wang_grtx_rows.csv", "reports/e172_knopp_patent_rows.csv", "reports/e186_legacy_patent_rows.csv", "reports/e187_biohaven_wo2023133256_rows.csv",
    "reports/e189_zhimeng_us11365181_rows.csv", "reports/e190_hansoh_wo2024067819_rows.csv", "reports/e191_valeant_us8293911_rows.csv",
    "reports/e192_biohaven_wo2023164537_rows.csv", "reports/e195_simcere_wo2014048165_rows.csv", "reports/e199_lundbeck_us10590067_rows.csv",
    "reports/e201_biohaven_wo2023164536_rows.csv", "reports/e202_biohaven_wo2023164538_rows.csv", "reports/e207_ono_us10196358_rows.csv",
    "reports/e208_biohaven_us12351559_rows.csv"]

STEPS = [
    Step("0.1", 0, "check_environment", note="libraries, Vina exe, folders (no outputs; runs only when selected with --only/--stages 0)"),
    # 1 benchmark + HTS
    Step("1.1", 1, "download_chembl", produces=["data/raw/chembl"], note="ChEMBL KCNQ1-5 download (internet)"),
    Step("1.2", 1, "inspect_chembl", needs=["data/raw/chembl"], note="writes the assay review template (no tracked output)"),
    Step("1.3", 1, "apply_assay_labels", kind="INPUT", produces=["data/processed/kv7_assay_labels.csv"], needs=["data/raw/chembl"], note="needs the assay template reviewed by hand after 1.2"),
    Step("1.4", 1, "build_benchmark", produces=["data/processed/kv7_benchmark_compounds.csv"], needs=["data/processed/kv7_assay_labels.csv"]),
    Step("1.5", 1, "download_pubchem_hts", produces=["data/processed/pubchem_hts_compounds.csv"], note="AIDs 2239/2287/2603/2558 (internet)"),
    Step("1.6", 1, "build_hts_benchmark", kind="ONE_TIME", produces=["data/processed/hts_split.csv", "reports/hts_split_report.json"],
         needs=["data/processed/pubchem_hts_compounds.csv", "data/processed/kv7_benchmark_compounds.csv"], note="frozen split; refuses to overwrite"),
    Step("1.7", 1, "evaluate_hts", kind="ONE_TIME", produces=["reports/hts_evaluation.json"], needs=["data/processed/hts_split.csv"], note="run-once validation"),
    Step("1.8", 1, "train_hts_models", produces=["reports/hts_final_candidate.json", "reports/hts_dev_oof_scores.csv"], needs=["data/processed/hts_split.csv"], note="dev-fold development of C2 (slow the first time)"),
    Step("1.9", 1, "locked_hts_test", ["--confirm-single-use"], "ONE_TIME", produces=["reports/hts_locked_done.json"], needs=["reports/hts_final_candidate.json"], note="single use"),
    Step("1.10", 1, "applicability_domain", produces=["reports/hts_ad_thresholds.json"], needs=["reports/hts_dev_oof_scores.csv"]),
    Step("1.11", 1, "fetch_unused_inactives", produces=["data/processed/hts_unused_inactives.csv"], note="internet"),
    Step("1.12", 1, "fetch_cross_assay", produces=["data/processed/hts_cross_assay.csv"], note="internet"),
    Step("1.13", 1, "set_cross_assay_roles", produces=["data/processed/cross_assay_aids.csv"], needs=["data/processed/hts_cross_assay.csv"]),
    Step("1.14", 1, "cross_activity_model", ["--workers", "{W}"], produces=["data/processed/hts_cross_labels.csv"], workers=True),
    # 2 literature
    Step("2.1", 2, "", kind="MANUAL", needs=MANUAL_TABLES, note="hand-extracted patent/paper tables; no script creates them. This is a CHECK only"),
    Step("2.2", 2, "build_medchem_pool", produces=["data/processed/e63_medchem_pool.csv"], note="internet"),
    Step("2.3", 2, "bindingdb_extract", produces=["data/external/bindingdb_kcnq.tsv"], note="needs the BindingDB patents zip in data/external"),
    Step("2.4", 2, "bindingdb_worklist", produces=["reports/bindingdb_candidates.csv"], needs=["data/external/bindingdb_kcnq.tsv"]),
    Step("2.5", 2, "e166_new_source_audit", produces=["reports/e166_audit_rows.csv"], needs=["reports/bindingdb_candidates.csv"]),
    Step("2.6", 2, "build_e167_papers", produces=["reports/e167_new_paper_compounds_2.csv"]),
    Step("2.7", 2, "e185_paper_table_overlap", produces=["reports/e185_series_not_in_pool.csv"], needs=["reports/e166_audit_rows.csv"]),
    Step("2.8", 2, "build_all_extractions", produces=["reports/all_extractions_combined.csv"], needs=["reports/e54_s4_parsed.csv"]),
    # 3 caches
    Step("3.1", 3, "e194_confirm_C", ["--workers", "{W}"], "LONG", produces=["reports/e194_pass1_cache.pkl"], needs=["reports/hts_final_candidate.json", "reports/all_extractions_combined.csv"], workers=True, note="pass-1 cache (hours)"),
    Step("3.2", 3, "e196_bagw_under_c", ["--workers", "{W}"], "LONG", produces=["reports/e196_pass1_cache.pkl", "reports/e196_result.json"], needs=["reports/e194_pass1_cache.pkl"], workers=True, note="pass-1 cache (hours)"),
    # 4 vendor
    Step("4.1", 4, "fetch_admet_data", ["--set", "all"], produces=["data/admet"], note="internet"),
    Step("4.2", 4, "fetch_efflux_chembl", produces=["data/admet"], note="internet"),
    Step("4.3", 4, "train_admet", ["--set", "all"], produces=["models/admet_*.joblib"], needs=["data/admet"]),
    Step("4.4", 4, "score_new_library", ["--library", "{CATALOGUE}", "--smiles-col", "smiles", "--id-col", "id", "--workers", "{W}"], "INPUT", produces=["reports/new_candidates.csv"],
         needs=["reports/hts_final_candidate.json", "reports/hts_ad_thresholds.json"], input_flag="catalogue", workers=True, note="needs --catalogue FILE (vendor catalogue csv with smiles,id columns)"),
    Step("4.5", 4, "predict_admet", ["--library", "reports/new_candidates.csv", "--out", "reports/library_admet_new.csv"], produces=["reports/library_admet_new.csv"], needs=["reports/new_candidates.csv", "models/admet_*.joblib"]),
    Step("4.6", 4, "predict_safety", ["--library", "reports/new_candidates.csv", "--out", "reports/library_safety_new.csv"], produces=["reports/library_safety_new.csv"], needs=["reports/new_candidates.csv", "models/admet_*.joblib"]),
    Step("4.7", 4, "practical_filters", ["--library", "reports/new_candidates.csv", "--out", "reports/library_practical_new.csv"], produces=["reports/library_practical_new.csv"], needs=["reports/new_candidates.csv"]),
    Step("4.8", 4, "check_availability", ["--table", "reports/new_candidates.csv", "--out", "reports/library_availability_new.csv"], produces=["reports/library_availability_new.csv"], needs=["reports/new_candidates.csv"], note="optional; availability is never counted in the flags (skipped by default, use --only 4.8)", input_flag="__optional__"),
    Step("4.9", 4, "build_phase3_table", ["--tag", "new"], produces=["reports/phase3_table_new.csv"], needs=["reports/new_candidates.csv", "reports/library_admet_new.csv", "reports/library_safety_new.csv", "reports/library_practical_new.csv", "data/processed/hts_cross_labels.csv"]),
    # 5 production
    Step("5.1", 5, "e212_retrain_pool", ["--workers", "{W}"], "LONG", produces=["models/c_production_v2.joblib", "models/w_production_v3.joblib", "reports/phase3_table_newC2.csv"],
         needs=["reports/e196_pass1_cache.pkl", "reports/e196_result.json", "reports/phase3_table_new.csv", "reports/hts_final_candidate.json"], workers=True, note="THE production fit; refuses to overwrite c_production_v2"),
    # 6 design + modules
    Step("6.1", 6, "e219_stratified_cro_design", kind="ONE_TIME", produces=["reports/e219_result.json", "reports/e219_cro_design.csv"], needs=["reports/phase3_table_newC2.csv"]),
    Step("6.2", 6, "e220_controls_le_temporal", ["--skip-dates"], "ONE_TIME", produces=["reports/e220_result.json", "reports/e220_design.csv"], needs=["reports/e219_cro_design.csv", "reports/all_extractions_combined.csv"]),
    Step("6.3", 6, "e222_specialists_and_potency", kind="ONE_TIME", produces=["reports/e222_result.json", "reports/e222_part1_loso.csv"], needs=["reports/all_extractions_combined.csv"]),
    Step("6.4", 6, "e226_routing_and_selection", kind="ONE_TIME", produces=["reports/e226_result.json", "reports/e226_compound_scores.csv"], needs=["reports/all_extractions_combined.csv"]),
    Step("6.5", 6, "e227_union_mix_router_design", kind="ONE_TIME", produces=["reports/e227_result.json", "reports/e227_vendor_families.csv"], needs=["reports/e226_compound_scores.csv", "reports/phase3_table_newC2.csv"]),
    Step("6.6", 6, "e228_followup_ranker", ["train"], "ONE_TIME", produces=["models/e228_followup_v1.joblib"], needs=["reports/e227_result.json", "reports/all_extractions_combined.csv"]),
    # 7 round 1
    Step("7.1", 7, "e229_round1_package", ["build"], "ONE_TIME", produces=["reports/e229_master.csv", "reports/e229_order_sheet.csv", "reports/e229_assay_spec.md"], needs=["reports/e220_design.csv", "reports/phase3_table_newC2.csv"], note="send ONLY order_sheet and assay_spec to the vendor/CRO"),
    Step("7.2", 7, "", kind="LAB", needs=["reports/e229_order_sheet.csv"], note="wet lab: not automated. Substitution if needed: scripts\\run.py e229_round1_package substitute --unavailable IDS --reason TEXT"),
    Step("7.3", 7, "e229_round1_package", ["readout", "--results", "{LAB}", "--tag", "{TAG}"], "INPUT", produces=["reports/e229_readout_{TAG}.json"], needs=["reports/e229_master.csv"], input_flag="lab_results", note="needs --lab-results FILE and --tag TAG"),
]
BYID = {s.id: s for s in STEPS}


def exists(pattern: str) -> bool:
    return bool(list(ROOT.glob(pattern))) if "*" in pattern else (ROOT / pattern).exists()


def sub(text, opts):
    return text.replace("{W}", str(opts.workers)).replace("{CATALOGUE}", str(opts.catalogue or "")).replace("{LAB}", str(opts.lab_results or "")).replace("{TAG}", str(opts.tag or ""))


def outputs(step, opts):
    return [sub(p, opts) for p in step.produces]


def is_done(step, opts):
    outs = outputs(step, opts)
    return bool(outs) and all(exists(o) for o in outs)


def parse_ids(text):
    return [t.strip() for t in text.split(",") if t.strip()] if text else []


def select(opts):
    ids = [s.id for s in STEPS]
    if opts.only:
        sel = parse_ids(opts.only)
    else:
        sel = ids
        if opts.stages:
            st = {int(x) for x in parse_ids(opts.stages)}
            sel = [i for i in sel if BYID[i].stage in st]
        if opts.from_:
            sel = [i for i in sel if ids.index(i) >= ids.index(opts.from_)]
        if opts.to:
            sel = [i for i in sel if ids.index(i) <= ids.index(opts.to)]
    sel = [i for i in sel if i not in parse_ids(opts.skip)]
    bad = [i for i in sel if i not in BYID]
    if bad:
        raise SystemExit(f"unknown step id(s): {bad} (see --list)")
    return [i for i in ids if i in sel]


def status_of(step, opts, produced_now):
    """returns (code, text). codes: DONE TODO BLOCKED NEEDS-INPUT ONE-TIME SKIP-OPT LAB"""
    if step.kind == "MANUAL":
        miss = [n for n in step.needs if not exists(n)]
        return ("DONE", "all hand tables present") if not miss else ("BLOCKED", f"{len(miss)} hand table(s) missing: " + ", ".join(Path(m).name for m in miss[:4]) + (" ..." if len(miss) > 4 else ""))
    if step.kind == "LAB":
        return ("LAB", "not automated (wet lab)")
    if step.script == "" or (step.id == "0.1"):
        return ("TODO", "runs only when selected")
    if step.kind == "INPUT" and step.input_flag in ("catalogue", "lab_results"):
        if is_done(step, opts) and not (step.input_flag == "lab_results" and not opts.tag):
            return ("DONE", "outputs present")
        val = getattr(opts, step.input_flag)
        if not val:
            return ("NEEDS-INPUT", f"needs --{step.input_flag.replace('_', '-')} FILE")
        if not Path(val).exists():
            return ("NEEDS-INPUT", f"file not found: {val}")
        if step.id == "7.3" and not opts.tag:
            return ("NEEDS-INPUT", "needs --tag")
    if step.input_flag == "__optional__":
        return ("DONE", "outputs present") if is_done(step, opts) else ("SKIP-OPT", "optional; select with --only")
    if is_done(step, opts):
        return ("DONE", "outputs present")
    miss = [n for n in step.needs if not exists(sub(n, opts)) and sub(n, opts) not in produced_now]
    if miss:
        return ("BLOCKED", "missing: " + ", ".join(miss[:3]) + (" ..." if len(miss) > 3 else ""))
    if step.kind == "ONE_TIME":
        return ("ONE-TIME", "not done; needs --allow-one-time")
    if step.kind == "INPUT" and step.id == "1.3":
        return ("TODO", "assumes the assay template was reviewed by hand")
    return ("TODO", "")


def cmd_for(step, opts):
    args = [sub(a, opts) for a in step.args]
    return [sys.executable, str(HERE / "run.py"), step.script] + args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--stages")
    ap.add_argument("--only")
    ap.add_argument("--from", dest="from_")
    ap.add_argument("--to")
    ap.add_argument("--skip")
    ap.add_argument("--rerun")
    ap.add_argument("--reason")
    ap.add_argument("--allow-one-time", action="store_true")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--catalogue")
    ap.add_argument("--lab-results")
    ap.add_argument("--tag")
    opts = ap.parse_args()

    if opts.list:
        for s in STEPS:
            print(f"{s.id:5s} stage {s.stage} {s.kind:8s} {s.script or '(manual/lab)':32s} {' '.join(s.args)[:60]}")
        return
    if opts.rerun and not opts.reason:
        raise SystemExit("--rerun needs --reason TEXT (it is written to the run log)")
    for r in parse_ids(opts.rerun):
        if r in BYID and BYID[r].kind == "ONE_TIME" and is_done(BYID[r], opts):
            raise SystemExit(f"step {r} is ONE-TIME and done: it cannot be rerun from here (use the script's own --force-rescore with a logged reason)")

    sel = select(opts)
    rerun = set(parse_ids(opts.rerun))
    produced_now: set = set()
    plan = []
    for i in sel:
        s = BYID[i]
        code, why = status_of(s, opts, produced_now)
        explicit = bool(opts.only) and i in parse_ids(opts.only)
        action = None
        if i in rerun:
            action = None if code == "BLOCKED" else "RERUN"
        elif code == "TODO" and (s.produces or explicit):
            action = "RUN"
        elif code == "SKIP-OPT" and explicit:
            action = "RUN"
        elif code == "ONE-TIME" and opts.allow_one_time:
            action = "RUN (one-time)"
        if action:
            produced_now.update(outputs(s, opts))
        plan.append((s, code, why, action))

    show_status = opts.status or not (opts.run or opts.dry_run)
    if show_status or opts.dry_run:
        print(f"{'step':5s} {'status':9s} {'action':14s} {'script':30s} detail")
        for s, code, why, action in plan:
            print(f"{s.id:5s} {code:9s} {(action or '-'):14s} {(s.script or '(manual/lab)'):30s} {why or s.note}"[:200])
        todo = [p for p in plan if p[3]]
        print(f"\n{len(todo)} step(s) would run; {sum(1 for p in plan if p[1] == 'DONE')} done; {sum(1 for p in plan if p[1] == 'BLOCKED')} blocked; {sum(1 for p in plan if p[1] == 'NEEDS-INPUT')} waiting for your input; {sum(1 for p in plan if p[1] == 'ONE-TIME')} one-time not done.")
        if opts.dry_run or not opts.run:
            for s, code, why, action in todo:
                print("  would run:", " ".join(cmd_for(s, opts)[2:]))
            return

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    logf = open(ROOT / "logs" / f"pipeline_{ts}.log", "w", encoding="utf-8")
    record = dict(started=ts, selection=sel, options={k: v for k, v in vars(opts).items() if v not in (None, False)}, steps=[])

    def log(msg):
        print(msg)
        logf.write(msg + "\n")
        logf.flush()
    log(f"pipeline run {ts}; reason for reruns: {opts.reason or '-'}")
    failed = False
    for s, code, why, action in plan:
        if code == "BLOCKED" and not action:
            log(f"[{s.id}] BLOCKED: {why}")
            record["steps"].append(dict(id=s.id, status="BLOCKED", why=why))
            if not opts.keep_going:
                log("stopping (use --keep-going to continue with independent steps)")
                failed = True
                break
            continue
        if not action:
            log(f"[{s.id}] {code}{(': ' + why) if why else ''} - not run")
            record["steps"].append(dict(id=s.id, status=code))
            continue
        if s.kind == "LONG" and not opts.yes:
            if not sys.stdin.isatty():
                log(f"[{s.id}] LONG step needs --yes when not interactive; stopping")
                failed = True
                break
            if input(f"[{s.id}] {s.script} can take hours. Run it? [y/N] ").strip().lower() != "y":
                log(f"[{s.id}] declined")
                record["steps"].append(dict(id=s.id, status="DECLINED"))
                continue
        miss = [n for n in s.needs if not exists(sub(n, opts))]
        if miss and s.kind != "MANUAL":
            log(f"[{s.id}] BLOCKED at run time (an earlier step did not produce): {', '.join(miss[:3])}")
            record["steps"].append(dict(id=s.id, status="BLOCKED", why="missing " + ", ".join(miss[:3])))
            failed = True
            if not opts.keep_going:
                break
            continue
        cmd = cmd_for(s, opts)
        log(f"[{s.id}] RUN {' '.join(cmd[2:])}")
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        sec = round(time.time() - t0, 1)
        ok = r.returncode == 0 and (not s.produces or all(exists(o) for o in outputs(s, opts)))
        log(f"[{s.id}] {'OK' if ok else 'FAILED'} rc={r.returncode} {sec}s" + ("" if ok or r.returncode else " (finished but expected outputs are missing)"))
        record["steps"].append(dict(id=s.id, script=s.script, status="OK" if ok else "FAILED", rc=r.returncode, seconds=sec, reason=opts.reason if action == "RERUN" else ""))
        if not ok and not opts.keep_going:
            failed = True
            break
    record["failed"] = failed
    (ROOT / "reports" / f"pipeline_run_{ts}.json").write_text(json.dumps(record, indent=1))
    log("done" + (" WITH FAILURE/BLOCK" if failed else ""))
    logf.close()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
