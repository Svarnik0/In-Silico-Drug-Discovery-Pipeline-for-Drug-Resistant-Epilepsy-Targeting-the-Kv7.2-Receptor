#!/usr/bin/env python
"""
E54d: Angelini-internal test. Does plain C2 rank the novel positives of the NEW Angelini patents above property-matched decoys?
Declared in docs/experiment_log.md BEFORE this script was run. Nothing is retrained. Same decoy procedure, same cluster-weighted AUC, same verdict rule as E53d/E54b.
Sets (each scored against ITS OWN decoys; each set is a separate test; series = Butina 0.50 within the set):
  S3  Angelini ureas WO2024121048   reports/e54_s3_parsed_novel.csv   (required)
  S5a Angelini WO2025252599         reports/e54_s5a_parsed_novel.csv  (optional, only if its gate passed)
  S5b Angelini WO2025252600         reports/e54_s5b_parsed_novel.csv  (optional, only if its gate passed)
Reference (NOT a new test, already reported in E54b): S2 amides WO2024121046 = reports/e54_source2_parsed_novel.csv, used for the dependence check and as a repeat row.
Verdict per set with >= 6 series: GENERALISES if C2 >= 0.65 AND lower bound > 0.5 AND lower bound without the largest series > 0.5 AND C2 - B0 >= 0.10;
  FAILS if C2 < 0.55; otherwise INCONCLUSIVE. A set with < 6 series gets "descriptive, no verdict". Matching check: B0 plain AUC on the set's decoys <= 0.58, else no verdict.
Dependence check (declared): for each set, the number of positives with max Tanimoto >= 0.5 to an S2 amide (and to an Icagen positive), and the secondary row "max sim to S2 < 0.5".
Statement (declared): any result is an Angelini-chemistry statement. It is NOT a cross-company statement and does not change the E54b reading.
Usage: python scripts/angelini_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--sets s3,s5a,s5b] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
FILES = {"s3": "e54_s3_parsed_novel.csv", "s5a": "e54_s5a_parsed_novel.csv", "s5b": "e54_s5b_parsed_novel.csv"}


def load(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d = d[[Chem.MolFromSmiles(s) is not None for s in d["smiles"]]].drop_duplicates("smiles").reset_index(drop=True)
    return list(d["smiles"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--sets", default="s3")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    names = [s.strip().lower() for s in a.sets.split(",") if s.strip()]
    sets = {n: load(R / FILES[n]) for n in names}
    s2 = load(R / "e54_source2_parsed_novel.csv")
    ic = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(ic, "source"), col(ic, "smiles", "bindingdb_smiles", "smiles_std")
    ic = ic[ic[src].isin(PASSED)]
    if "new_positive" in ic.columns:
        ic = ic[ic["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic_smi = list(ic[ic[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())

    pos, setof = [], []
    for n, lst in list(sets.items()) + [("s2", s2)]:
        pos += lst
        setof += [n] * len(lst)
    setof = np.array(setof)
    print("Positives per set: " + ", ".join(f"{n} {int((setof == n).sum())}" for n in list(sets) + ["s2"]))
    fps = {n: [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in lst] for n, lst in list(sets.items()) + [("s2", s2), ("ic", ic_smi)]}
    # dependence check
    for n in sets:
        s2sim = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fps["s2"])) for f in fps[n]])
        icsim = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fps["ic"])) for f in fps[n]])
        print(f"[dependence] {n}: max Tanimoto >= 0.5 to an S2 amide: {(s2sim >= 0.5).sum()} of {len(s2sim)}; to an Icagen positive: {(icsim >= 0.5).sum()} of {len(icsim)}")
        sets[n] = (sets[n], s2sim)

    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        mol = standardize(s)
        if mol is not None:
            pool.append(Chem.MolToSmiles(mol))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pp, pm_all = props(pos), props(pool)
    sc = StandardScaler().fit(np.vstack([pp, pm_all]))
    zp, zm = sc.transform(pp), sc.transform(pm_all)
    used = np.zeros(len(pool), bool)
    k = min(a.per_pos, max(1, len(pool) // (2 * len(pos))))
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos))])
    own = {}
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:k]
        used[idx] = True
        own[int(i)] = idx
    print(f"Decoy pool {len(pool)}; {k} matched decoys per positive ({k * len(pos)} in total)")

    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b_pos, b_dec = b0.decision_function(scal.transform(pp)), b0.decision_function(scal.transform(pm_all))
    pc_, pd_ = compute_features(pos, a.workers)
    mc_, md_ = compute_features(pool, a.workers)
    model = fit(X, y, par)
    c_pos = model.predict_proba(matrix(pc_, pd_, keep))[:, 1]
    c_dec = model.predict_proba(matrix(mc_, md_, keep))[:, 1]

    def per_pos(members, sp_, sd_):
        dec = np.concatenate([own[int(i)] for i in members])
        return np.array([share(sp_[i], sd_[dec]) for i in members])

    out = {}

    def block(name, members, labels):
        members = np.asarray(members)
        c2, bb = per_pos(members, c_pos, c_dec), per_pos(members, b_pos, b_dec)
        full, fullb = np.zeros(len(pos)), np.zeros(len(pos))
        full[members], fullb[members] = c2, bb
        m, b0m = cw_mean(full, labels, members), cw_mean(fullb, labels, members)
        lo, hi = boot(full, labels, members, a.n_boot, rng)
        ns = len(np.unique(labels[members]))
        print(f"{name:46s}{len(members):4d}{ns:7d}{m:11.3f}   [{lo:5.3f},{hi:5.3f}]{b0m:8.3f}{m - b0m:+8.3f}   B0 plain {bb.mean():.3f}")
        out[name] = {"n": int(len(members)), "series": ns, "c2": m, "ci": [lo, hi], "b0": b0m, "b0_plain": float(bb.mean())}
        return m, lo, b0m, bb.mean(), ns

    verdict = lambda c, l, lb, b: "GENERALISES" if (c >= 0.65 and l > 0.5 and lb > 0.5 and c - b >= 0.10) else "FAILS" if c < 0.55 else "INCONCLUSIVE"
    print(f"\n{'set':46s}{'n':>4s}{'series':>7s}{'C2 cw-AUC':>11s}{'95% CI':>18s}{'B0 cw':>8s}{'C2-B0':>8s}")
    verdicts = {}
    for n in names:
        idx = np.where(setof == n)[0]
        _, s2sim = sets[n]
        lab, _ = butina([pos[i] for i in idx])
        labels = np.zeros(len(pos), int)
        labels[idx] = lab
        m, lo, b0m, b0p, ns = block(f"PRIMARY {n}, all series", idx, labels)
        big = np.argmax(np.bincount(lab))
        sub = idx[lab != big]
        lb = block(f"{n} without the largest series", sub, labels)[1] if len(sub) > 2 and len(np.unique(lab)) > 1 else float("nan")
        far = idx[s2sim < 0.5]
        if len(far) > 2:
            block(f"{n}, max sim to S2 amides < 0.5", far, labels)
        if ns < 6:
            verdicts[n] = "descriptive, no verdict (< 6 series)"
        elif b0p > 0.58 and not a.quick:
            verdicts[n] = "no verdict (matching inadequate, B0 > 0.58)"
        else:
            verdicts[n] = verdict(m, lo, lb, b0m)
    idx2 = np.where(setof == "s2")[0]
    lab2, _ = butina(s2)
    l2 = np.zeros(len(pos), int)
    l2[idx2] = lab2
    block("S2 amides (reference, repeat of E54b)", idx2, l2)
    print("\n== PRE-DECLARED READING ==")
    for n, v in verdicts.items():
        print(f"{n}: {v}")
    print("Statement: Angelini-chemistry only; not a cross-company statement; E54b reading unchanged. See the dependence lines above.")
    out["verdicts"] = verdicts
    (R / "angelini_eval.json").write_text(json.dumps(out, indent=2))
    print("Saved reports/angelini_eval.json")


if __name__ == "__main__":
    main()
