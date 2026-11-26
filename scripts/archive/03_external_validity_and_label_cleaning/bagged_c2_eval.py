#!/usr/bin/env python
"""
E68: bagged C2. Declared in docs/experiment_log.md BEFORE this script was run.
BASE = the standing single C2; BAG = mean logit of N stratified-bootstrap C2 models (default 8; seeds SEED + 700 + i); MEMBER = the members scored individually (per-positive shares averaged).
Icagen (80 positives), 50 own matched decoys per positive (E62 allocation), cluster-weighted share outscored, paired series bootstrap. Matching check: B0 plain <= 0.58.
Gates: (a) BAG - BASE >= +0.03 (lower bound > 0); (b) BAG - MEMBER >= +0.02 (lower bound > 0); (c) dev HTS out-of-fold AUC BAG - BASE >= -0.01 (bag rebuilt in every training fold);
(d) Angelini once, only if (a)-(c) pass: pooled over sets with B0 plain <= 0.58, BAG - BASE > 0 and BAG - MEMBER > 0.
E72 (--confirm): the single Angelini confirmation of BAG8 although its Icagen gate (a) was missed in E68 (a disclosed departure from the freeze rule, declared in the log first); pooled over matching-ok sets: BAG - BASE > 0, BAG - MEMBER > 0, and BAG - BASE > 0 in at least half of the matching-ok sets.
Usage: python scripts/bagged_c2_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--bag 8] [--quick]     (about 8 + 40 fits; allow roughly an hour and a half)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import FILES, build_decoys, load_smiles
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def boot_idx(y, seed):
    r = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.r_[r.choice(pos, len(pos)), r.choice(neg, len(neg))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--bag", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--confirm", action="store_true", help="E72: ONLY the single Angelini confirmation of the 8-model bag (skips the Icagen and out-of-fold parts)")
    a = ap.parse_args()
    if a.confirm and a.quick:
        raise SystemExit("--confirm must not be combined with --quick: the single Angelini confirmation would be spent on a smoke-test model.")
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    marker = R / ("e72_confirmation_done.json" if a.confirm else "e68_confirmation_done.json")
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
        a.bag = min(a.bag, 3)
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    base = fit(X, y, par)
    members = [fit(X[boot_idx(y, SEED + 700 + i)], y[boot_idx(y, SEED + 700 + i)], par) for i in range(a.bag)]
    print(f"Fitted BASE and {a.bag} bootstrap members")

    def feats(smiles):
        cc, dd = compute_features(list(smiles), a.workers)
        return matrix(cc, dd, keep)

    def sc(Xm):
        s = {"BASE": logit(base.predict_proba(Xm)[:, 1])}
        mem = [logit(m.predict_proba(Xm)[:, 1]) for m in members]
        s["BAG"] = np.mean(mem, axis=0)
        s["mem"] = mem
        return s

    # ---------------- Icagen ----------------
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    lab_ic, _ = butina(ic)
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm = props(pool)
    S_pool = sc(feats(pool))
    print(f"Decoy pool {len(pool)}; pool-score Spearman BASE vs BAG {spearmanr(S_pool['BASE'], S_pool['BAG'])[0]:.2f}")
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi_: b0.decision_function(scal.transform(props(list(smi_))))
    b_pool = b0s(pool)

    def per_pos(pos, own, S):
        idx = np.arange(len(pos))
        per = {k: np.array([share(S[k][i], S_pool[k][own[i]]) for i in idx]) for k in ("BASE", "BAG")}
        mem = [np.array([share(S["mem"][j][i], S_pool["mem"][j][own[i]]) for i in idx]) for j in range(len(S["mem"]))]
        per["MEMBER"] = np.mean(mem, axis=0)
        per["mem_each"] = mem
        bp = b0s(pos)
        per["B0"] = np.array([share(bp[i], b_pool[own[i]]) for i in idx])
        return per

    def summarize(name, per, labels, idx):
        r = {k: cw_mean(per[k], labels, idx) for k in ("BASE", "BAG", "MEMBER", "B0")}
        for nm, v, w in (("BAG-BASE", "BAG", "BASE"), ("BAG-MEMBER", "BAG", "MEMBER"), ("BASE-MEMBER", "BASE", "MEMBER")):
            r[nm] = cw_mean(per[v] - per[w], labels, idx)
            r[nm + "_ci"] = boot(per[v], labels, idx, a.n_boot, rng, w=per[w])
        r["b0_plain"] = float(per["B0"][idx].mean())
        each = [cw_mean(m, labels, idx) for m in per["mem_each"]]
        r["members"] = each
        print(f"{name:22s} n {len(idx):3d} series {len(np.unique(labels[idx])):2d}  BASE {r['BASE']:.3f}  BAG {r['BAG']:.3f}  MEMBER mean {r['MEMBER']:.3f}  B0 {r['B0']:.3f} (plain {r['b0_plain']:.3f})")
        print(f"{'':22s} BAG-BASE {r['BAG-BASE']:+.3f} [{r['BAG-BASE_ci'][0]:+.3f}, {r['BAG-BASE_ci'][1]:+.3f}]   BAG-MEMBER {r['BAG-MEMBER']:+.3f} [{r['BAG-MEMBER_ci'][0]:+.3f}, {r['BAG-MEMBER_ci'][1]:+.3f}]   BASE-MEMBER {r['BASE-MEMBER']:+.3f} [{r['BASE-MEMBER_ci'][0]:+.3f}, {r['BASE-MEMBER_ci'][1]:+.3f}]")
        print(f"{'':22s} members: min {min(each):.3f}, max {max(each):.3f}, mean {np.mean(each):.3f}")
        return r

    def confirm(out, finish):
        if marker.exists():
            raise SystemExit(f"{marker} exists: the single Angelini confirmation was already run. Not repeated.")
        print("\n== CONFIRMATION (once): Angelini S2, S3, S5a, S5b ==")
        pos, setof, labels, off = [], [], [], 0
        for n_, f in FILES.items():
            lst = load_smiles(R / f)
            if lst:
                lb, _ = butina(lst)
                pos += lst
                setof += [n_] * len(lst)
                labels += list(lb + off)
                off += int(lb.max()) + 1
        setof, labels = np.array(setof), np.array(labels)
        own2, k = build_decoys(pos, pool, pm, a.per_pos)
        per2 = per_pos(pos, own2, sc(feats(pos)))
        ok_idx, sets_out = [], {}
        for n_ in FILES:
            idx = np.where(setof == n_)[0]
            if len(idx):
                r = summarize(n_, per2, labels, idx)
                sets_out[n_] = r
                if r["b0_plain"] <= 0.58:
                    ok_idx += list(idx)
                else:
                    print(f"   {n_}: matching check FAILED (B0 plain {r['b0_plain']:.3f}); excluded from the pooled gate (d)")
        out["angelini_sets"] = sets_out
        if ok_idx:
            pooled = summarize("POOLED (matching ok)", per2, labels, np.array(ok_idx))
            out["angelini_pooled"] = pooled
            gd = pooled["BAG-BASE"] > 0 and pooled["BAG-MEMBER"] > 0
            if a.confirm:
                okn = [n_ for n_ in sets_out if sets_out[n_]["b0_plain"] <= 0.58]
                npos = sum(sets_out[n_]["BAG-BASE"] > 0 for n_ in okn)
                half = npos >= len(okn) / 2
                print(f"   matching-ok sets {okn}; BAG - BASE > 0 in {npos} of {len(okn)}: {'consistent' if half else 'NOT consistent'}")
                gd = gd and half
            v = "ACCEPTED as a computational result (all gates a-d passed); Angelini chemistry only" if gd else "REJECTED: the confirmation contradicts (d); plain C2 stays"
        else:
            v = "NO VERDICT on (d): no Angelini set passed matching; BAG NOT accepted, plain C2 stays"
        marker.write_text(json.dumps({"done": True}))
        finish(v)
        print("Statement: Angelini sets are close analogues of one another (E44 limit); not a cross-company statement.")

    if a.confirm:
        out_c = {}

        def finish_c(v):
            print(f"\n== PRE-DECLARED READING (E72) == {v}")
            out_c["verdict"] = v
            (R / "bagged_c2_confirm.json").write_text(json.dumps(out_c, indent=2, default=float))

        return confirm(out_c, finish_c)

    print("\n== DEVELOPMENT: Icagen ==")
    own, k = build_decoys(ic, pool, pm, a.per_pos)
    per = per_pos(ic, own, sc(feats(ic)))
    res = summarize("Icagen", per, lab_ic, np.arange(len(ic)))
    match_ok = res["b0_plain"] <= 0.58
    print(f"Matching check: B0 plain {res['b0_plain']:.3f} (<= 0.58): {'ok' if match_ok else 'FAILED, no verdict'}")
    ga = match_ok and res["BAG-BASE"] >= 0.03 and res["BAG-BASE_ci"][0] > 0
    gb = match_ok and res["BAG-MEMBER"] >= 0.02 and res["BAG-MEMBER_ci"][0] > 0

    print("\n== gate (c): dev HTS out-of-fold ==")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    oofb, oofg = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        Xt, yt = X[tr], y[tr]
        oofb[te] = logit(fit(Xt, yt, par).predict_proba(X[te])[:, 1])
        ms = []
        for i in range(a.bag):
            bi = boot_idx(yt, SEED + 700 + i)
            ms.append(logit(fit(Xt[bi], yt[bi], par).predict_proba(X[te])[:, 1]))
        oofg[te] = np.mean(ms, axis=0)
    ab, ag = roc_auc_score(y, oofb), roc_auc_score(y, oofg)
    gc = (ag - ab) >= -0.01
    print(f"OOF pooled AUC: BASE {ab:.3f}, BAG {ag:.3f}, BAG - BASE {ag - ab:+.3f}")
    print(f"\nGates: (a) BAG-BASE >= +0.03 with lower bound > 0: {'PASS' if ga else 'FAIL'}; (b) BAG-MEMBER >= +0.02 with lower bound > 0: {'PASS' if gb else 'FAIL'}; (c) HTS drop <= 0.01: {'PASS' if gc else 'FAIL'}")
    out = {"icagen": res, "oof": {"base": ab, "bag": ag}, "gates_abc": {"a": bool(ga), "b": bool(gb), "c": bool(gc)}}

    def finish(v):
        print(f"\n== PRE-DECLARED READING == {v}")
        out["verdict"] = v
        (R / "bagged_c2_eval.json").write_text(json.dumps(out, indent=2, default=float))

    if not (ga and gb and gc):
        return finish("REJECTED: plain C2 stays (gates a-c not all passed; Angelini sets NOT used)" if match_ok else "NO VERDICT (matching inadequate); Angelini sets NOT used")
    if a.quick:
        print("--quick: confirmation skipped.")
        return
    return confirm(out, finish)


if __name__ == "__main__":
    main()
