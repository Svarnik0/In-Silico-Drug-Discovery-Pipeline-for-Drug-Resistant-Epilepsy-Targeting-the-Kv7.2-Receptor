#!/usr/bin/env python
"""
E38: find purchasable analogues of the best-supported measured actives in a vendor catalogue (declared in the log first).
References: reports/chemotype_members.csv (E37) -> tiers 1-2, no counted flag, no nuisance alert, inactive on W236L (pore-site signature).
A catalogue compound is an analogue if its Morgan (r2, 2048 bit) Tanimoto to any reference is >= 0.50. Analogues get the C2 score (shown, not independent evidence),
the counted filters hERG / P-gp (both models) / SA / PAINS, and shown-not-counted nuisance alerts. Shortlist: no flag, no alert, up to 5 per reference chemotype, diversity 0.80.
Usage (as for score_new_library.py):
  python scripts/analog_search.py --library Enamine_Catalogue.csv --smiles-col <SMILES column> --id-col <ID column> [--workers 4]
Output: reports/analog_candidates.csv (all carried-forward analogues) and reports/analog_shortlist.csv. Needs chemotype_summary.py and the predictors in the scripts folder.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from admet_common import connectivity_key
from chem_utils import standardize
from chemotype_summary import alerts
from common import DIRS, PROJECT_DIR, ensure_directories
from train_hts_models import compute_features

RDLogger.DisableLog("rdApp.*")
SIM, TOP, PER_CHEMOTYPE, DIVERSITY = 0.50, 1500, 5, 0.80
HERE = next(p for p in Path(__file__).resolve().parents if (p / "common.py").exists())
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def run_predictors(lib, R, sfx=""):
    out = {}
    for script, o in (("predict_admet.py", R / f"analogs_admet{sfx}.csv"), ("predict_safety.py", R / f"analogs_safety{sfx}.csv"), ("practical_filters.py", R / f"analogs_practical{sfx}.csv")):
        r = subprocess.run([sys.executable, str(HERE / script), "--library", str(lib), "--out", str(o)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  WARNING {script} failed; its flags will NOT be counted:\n  {r.stderr.strip()[-300:]}")
            continue
        d = pd.read_csv(o)
        d["cid"] = d["cid"].astype(str)
        out[script] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True)
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--id-col", default=None)
    ap.add_argument("--sep", default=None)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--min-heavy", type=int, default=12)
    ap.add_argument("--max-heavy", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-hts", action="store_true")
    ap.add_argument("--refs", choices=["e38", "e41"], default="e38", help="e38: tiers 1-2, W236L-inactive (original). e41: W236L-ACTIVE, not active in 1511/2648, patch-clamp not inactive, no counted flag, no alert")
    ap.add_argument("--ref-alerts", choices=["exclude", "allow"], default="exclude", help="e41 only: exclude references with a nuisance alert (declared primary) or allow them (declared sensitivity). Analogues must always be alert-free")
    ap.add_argument("--tag", default="", help="e.g. ionchannel: writes analog_candidates_ionchannel.csv / analog_shortlist_ionchannel.csv instead of overwriting the untagged files")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    ensure_directories()
    R, P = DIRS["reports"], DIRS["processed"]

    mem = pd.read_csv(R / "chemotype_members.csv")
    if a.refs == "e38":
        ref = mem[(mem["tier"] <= 2) & (mem["n_flags"] == 0) & (mem["n_alerts"] == 0) & (mem["w236"] == "inactive")].reset_index(drop=True)
    else:
        from rdkit.ML.Cluster import Butina
        ev = pd.read_csv(R / "evidence_ranked_actives.csv")
        cross = ev["act_1511"].fillna(False).astype(bool) | ev["act_2648"].fillna(False).astype(bool)
        ref = ev[(ev["w236"] == "active") & ~cross & (ev["pc"] != "inactive") & (ev["n_flags"] == 0)].reset_index(drop=True)
        ref["n_alerts"] = [len(alerts(x)) for x in ref["smiles"]]
        print(f"E41 reference funnel: W236L-active {int((ev['w236']=='active').sum())}; not cross-active {int(((ev['w236']=='active') & ~cross).sum())}; "
              f"pc not inactive and no counted flag {len(ref)}; of these with a nuisance alert {int((ref['n_alerts']>0).sum())}")
        if a.ref_alerts == "exclude":
            ref = ref[ref["n_alerts"] == 0].reset_index(drop=True)
        _fp = [GEN.GetFingerprint(Chem.MolFromSmiles(x)) for x in ref["smiles"]]
        _d = []
        for i in range(1, len(_fp)):
            _d.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(_fp[i], _fp[:i])))
        _cl = Butina.ClusterData(_d, len(_fp), 0.5, isDistData=True) if len(_fp) > 1 else [(0,)]
        ref["chemotype"] = 0
        for k, mem_ in enumerate(_cl, 1):
            for i in mem_:
                ref.loc[i, "chemotype"] = k
        ref["tier"] = ref["pc"].map({"active": 1}).fillna(2).astype(int)   # E41 tiers: 1 = patch-clamp active, 2 = W236L-active only
    ref_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in ref["smiles"]]
    print(f"References: {len(ref)} compounds in {ref['chemotype'].nunique()} chemotypes ({int((ref['pc'] == 'active').sum())} patch-clamp active)")

    split = pd.read_csv(P / "hts_split.csv")
    hts_keys = {connectivity_key(m) for m in (Chem.MolFromSmiles(s) for s in split["smiles_std"]) if m is not None}
    sep, skip = a.sep, 0
    with open(a.library, "r", encoding="utf-8-sig", errors="replace") as fh:
        first = fh.readline().strip()
    if first.lower().startswith("sep="):
        sep, skip = (first[4:] or ",") if sep is None else sep, 1
    n = {"read": 0, "bad": 0, "size": 0, "dup": 0, "in_hts": 0}
    seen, rows, t0 = set(), [], time.time()
    thr = {0.4: 0, 0.5: 0, 0.6: 0, 0.7: 0}
    for chunk in pd.read_csv(a.library, sep=sep, engine="python" if sep is None else "c", chunksize=a.chunk, skiprows=skip):
        if a.max_rows is not None and n["read"] >= a.max_rows:
            break
        n["read"] += len(chunk)
        for i, r in chunk.iterrows():
            mol = standardize(r[a.smiles_col])
            if mol is None:
                n["bad"] += 1
                continue
            if not (a.min_heavy <= mol.GetNumHeavyAtoms() <= a.max_heavy):
                n["size"] += 1
                continue
            k = connectivity_key(mol)
            if k is None or k in seen:
                n["dup"] += 1
                continue
            seen.add(k)
            if k in hts_keys and not a.keep_hts:
                n["in_hts"] += 1
                continue
            sims = np.array(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(mol), ref_fps))
            best = int(sims.argmax())
            for t in thr:
                thr[t] += bool(sims[best] >= t)
            if sims[best] >= SIM:
                rows.append({"cid": str(r[a.id_col]) if a.id_col else f"row{i}", "smiles": Chem.MolToSmiles(mol), "sim_ref": round(float(sims[best]), 3),
                             "n_refs_ge_threshold": int((sims >= SIM).sum()), "ref_cid": ref.loc[best, "cid"], "ref_chemotype": int(ref.loc[best, "chemotype"]),
                             "ref_tier": int(ref.loc[best, "tier"]), "ref_pc_active": bool(ref.loc[best, "pc"] == "active"), "ref_smiles": ref.loc[best, "smiles"]})
        print(f"  read {n['read']} ({time.time() - t0:.0f} s); analogues so far {len(rows)}")
        sys.stdout.flush()
    print(f"Counts: {n}; analogues with max similarity >= 0.4 / 0.5 / 0.6 / 0.7: {thr[0.4]} / {thr[0.5]} / {thr[0.6]} / {thr[0.7]}")
    if not rows:
        raise SystemExit("No analogue at the declared threshold.")
    t = pd.DataFrame(rows).sort_values("sim_ref", ascending=False).head(TOP).reset_index(drop=True)

    final = joblib.load(PROJECT_DIR / "models" / "c2_final.joblib")
    c, d = compute_features(list(t["smiles"]), a.workers)
    t["score_C2"] = final["model"].predict_proba(np.hstack([c[:, final["keep"]].astype(np.float32), np.where(np.isfinite(d), d, np.nan)]))[:, 1]
    lib = R / f"analogs_input{sfx}.csv"
    t[["cid", "smiles"]].to_csv(lib, index=False)
    t["cid"] = t["cid"].astype(str)
    for df in run_predictors(lib, R, sfx).values():
        new = [c_ for c_ in df.columns if c_ not in ("cid", "smiles")]
        t = t.drop(columns=[c_ for c_ in new if c_ in t.columns]).merge(df[["cid"] + new], on="cid", how="left")
    f = pd.DataFrame(index=t.index)
    if "herg_flag" in t:
        f["herg_flag"] = t["herg_flag"].fillna(False).astype(bool)
    if all(c_ in t for c_ in ("pgp_flag", "abcb1_flag")):
        f["pgp_both"] = t[["pgp_flag", "abcb1_flag"]].fillna(False).astype(bool).all(axis=1)
    if "sa_class" in t:
        f["sa"] = t["sa_class"].isin(["CAUTION", "FAIL"])
    if "pains" in t:
        f["pains_alert"] = t["pains"].fillna("").astype(str).ne("")
    t["n_flags"] = f.sum(axis=1) if len(f.columns) else np.nan
    t["alert_text"] = [", ".join(alerts(s)) for s in t["smiles"]]
    t["n_alerts"] = t["alert_text"].ne("").astype(int)
    t["ref_order"] = t["ref_pc_active"].map({True: 0, False: 1})
    t = t.sort_values(["ref_tier", "ref_order", "sim_ref"], ascending=[True, True, False]).reset_index(drop=True)
    t.to_csv(R / f"analog_candidates{sfx}.csv", index=False)
    print("Counted flags among carried-forward analogues: " + (str({c_: int(f[c_].sum()) for c_ in f.columns}) if len(f.columns) else "NONE AVAILABLE (predictors failed)") +
          f"; with a nuisance alert: {int(t['n_alerts'].sum())} of {len(t)}")

    ok = t[(t["n_flags"].fillna(0) == 0) & (t["n_alerts"] == 0)]
    chosen, fps, per = [], [], {}
    for i, r in ok.iterrows():
        if per.get(r["ref_chemotype"], 0) >= PER_CHEMOTYPE:
            continue
        fp = GEN.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
        if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= DIVERSITY:
            continue
        chosen.append(i)
        fps.append(fp)
        per[r["ref_chemotype"]] = per.get(r["ref_chemotype"], 0) + 1
    s = ok.loc[chosen]
    cols = [c_ for c_ in ["cid", "smiles", "sim_ref", "ref_cid", "ref_chemotype", "ref_tier", "ref_pc_active", "score_C2", "n_flags", "bbb_votes", "dili_flag", "ref_smiles"] if c_ in s]
    s[cols].to_csv(R / f"analog_shortlist{sfx}.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\nShortlist: {len(s)} analogues of {s['ref_chemotype'].nunique()} reference chemotypes (no flag, no alert, <= {PER_CHEMOTYPE} per chemotype, diversity {DIVERSITY}).")
    print(s[cols].head(40).to_string(index=False, max_colwidth=55))
    print(f"\nSaved reports/analog_candidates{sfx}.csv and reports/analog_shortlist{sfx}.csv. An analogue is a hypothesis, not a measured active; C2 is not independent evidence here.")


if __name__ == "__main__":
    main()
