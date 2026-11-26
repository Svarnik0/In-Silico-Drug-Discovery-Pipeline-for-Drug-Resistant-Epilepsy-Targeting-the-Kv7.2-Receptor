#!/usr/bin/env python
"""Run any project script wherever it lives (scripts\\, scripts\\chembl_track\\, scripts\\archive\\*\\) with the right import path.

  python scripts\\run.py <script_name> [script arguments]     e.g.  python scripts\\run.py e212_retrain_pool --workers 8
  python scripts\\run.py --list [text]                        list scripts (core + archive) whose name contains text
  python scripts\\run.py --where <script_name>                print where it is
  python scripts\\run.py --check                              pre-flight: which pipeline steps (scripts\\pipeline_manifest.csv) already have their outputs on disk

Core pipeline scripts can still be started directly (python scripts\\x.py); archived experiments need this runner (or PYTHONPATH set to scripts and the archive folder).
Run from the project root. Nothing here changes how a script behaves: it only sets sys.path and starts the script as __main__.
"""
import csv
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIRS = [HERE, HERE / "chembl_track"] + sorted(p for p in (HERE / "archive").glob("*") if p.is_dir())


def find(name):
    name = name[:-3] if name.endswith(".py") else name
    for d in DIRS:
        if (d / f"{name}.py").exists():
            return d / f"{name}.py"
    return None


def check():
    mf = HERE / "pipeline_manifest.csv"
    rows = list(csv.DictReader(open(mf, encoding="utf-8")))
    print(f"{'step':5s} {'status':10s} {'script':34s} produces")
    for r in rows:
        outs = [o.strip() for o in r["produces"].split(";") if o.strip() and "/" in o and " " not in o.strip()]

        def present(o):
            return bool(list(ROOT.glob(o))) if "*" in o else (ROOT / o).exists()
        have = [o for o in outs if present(o)]
        st = "-" if not outs else ("DONE" if len(have) == len(outs) else ("PARTIAL" if have else "MISSING"))
        print(f"{r['step']:5s} {st:10s} {r['script']:34s} {r['produces'][:90]}")


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return
    if a[0] == "--list":
        t = a[1].lower() if len(a) > 1 else ""
        for d in DIRS:
            for p in sorted(d.glob("*.py")):
                if t in p.stem.lower():
                    print(f"{p.relative_to(HERE)}")
        return
    if a[0] == "--where":
        p = find(a[1])
        print(p if p else "not found")
        return
    if a[0] == "--check":
        check()
        return
    p = find(a[0])
    if p is None:
        raise SystemExit(f"script not found: {a[0]} (try --list)")
    paths = [str(d) for d in DIRS]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    sys.argv = [str(p)] + a[1:]
    runpy.run_path(str(p), run_name="__main__")


if __name__ == "__main__":
    main()
