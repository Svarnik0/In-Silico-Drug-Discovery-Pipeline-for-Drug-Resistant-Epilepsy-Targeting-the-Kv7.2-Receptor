#!/usr/bin/env python
"""
E70 (route 5): 3D shape + pharmacophore similarity to known Kv7 openers (retigabine, ICA-069673, ML213) as extra features for the frozen C2 recipe.
Declared in docs/experiment_log.md BEFORE this script was run. The three reference SMILES were written from memory and are NOT verified against PubChem: check them (printed at the start) before using the result.
Variants: C2; CP = C2 + 8 similarity features; CK = C2 + 8 features against 3 control references (dev HTS inactives of similar size; control for an added feature block).
Gates: (a) CP - C2 >= +0.03 on Icagen (lower bound > 0); (b) CP - CK >= +0.02 (lower bound > 0); (c) dev HTS out-of-fold AUC CP - C2 >= -0.01; (e) CP - C2 > 0 on Icagen positives with max Tanimoto < 0.35 to the references (n >= 20 needed); (d) Angelini once, only if (a),(b),(c),(e) pass: pooled over sets with B0 plain <= 0.58, CP - C2 > 0 and CP - CK > 0.
Usage: python scripts/ref_similarity_eval.py [--workers 8] [--n-boot 5000] [--per-pos 50] [--quick]
--quick = 30 boosting iterations and 2,500 dev negatives (smoke test, NOT a result). Features are cached in reports/e70_feat_cache.pkl (cache is keyed by SMILES and reference set).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Pharm2D import Generate, Gobbi_Pharm2D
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
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
REFS = {"retigabine": "CCOC(=O)Nc1ccc(NCc2ccc(F)cc2)cc1N",
        "ICA-069673": "O=C(Nc1cnc(Cl)nc1)c1ccc(F)c(F)c1",
        "ML213": "Cc1cc(C)c(NC(=O)C2CC3CCC2C3)c(C)c1"}
N_REF = 3
MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_R = None  # worker state: list of (usrcat descriptors per conformer, gobbi fingerprint)
_M = None  # Morgan fingerprints of the true references


def embed(mol, n):
    m = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = SEED
    ps.useRandomCoords = True
    cids = list(AllChem.EmbedMultipleConfs(m, n, ps))
    if not cids:
        return None, []
    m = Chem.RemoveHs(m)
    return m, cids


def usrcat_all(m, cids):
    return [rdMolDescriptors.GetUSRCAT(m, confId=c) for c in cids]


def _init(ref_smiles):
    global _R, _M
    _R, _M = [], []
    for i, s in enumerate(ref_smiles):
        mol = Chem.MolFromSmiles(s)
        m, cids = embed(mol, 10)
        if m is None:
            raise RuntimeError(f"reference {s} could not be embedded")
        _R.append((usrcat_all(m, cids), Generate.Gen2DFingerprint(mol, Gobbi_Pharm2D.factory)))
        if i < N_REF:
            _M.append(MG.GetFingerprint(mol))


def feat_one(smi):
    """Per reference (USRCAT max over conformer pairs, Gobbi Tanimoto) for all references (true then control), then Morgan Tanimoto to the true references."""
    out = np.full(2 * len(_R) + N_REF, np.nan, np.float32)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return out
    out[2 * len(_R):] = DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(mol), _M)
    try:
        fp = Generate.Gen2DFingerprint(mol, Gobbi_Pharm2D.factory)
        for j, (_, rfp) in enumerate(_R):
            out[2 * j + 1] = DataStructs.TanimotoSimilarity(fp, rfp)
    except Exception:
        pass
    try:
        if mol.GetNumHeavyAtoms() >= 3:
            m, cids = embed(mol, 3)
            if m is not None:
                qs = usrcat_all(m, cids)
                for j, (rd, _) in enumerate(_R):
                    out[2 * j] = max(rdMolDescriptors.GetUSRScore(q, r) for q in qs for r in rd)
    except Exception:
        pass
    return out


def block(raw, first):
    """8 features from raw rows: for refs first..first+2: usrcat, gobbi each, plus max of each. Identity (Morgan Tc = 1.0) blanks a TRUE reference's features."""
    n = len(_nref_total)
    us = raw[:, [2 * (first + j) for j in range(N_REF)]].copy()
    go = raw[:, [2 * (first + j) + 1 for j in range(N_REF)]].copy()
    if first == 0:
        same = raw[:, 2 * n:2 * n + N_REF] >= 0.999
        us[same], go[same] = np.nan, np.nan
    with np.errstate(all="ignore"):
        mu, mg = np.nanmax(np.where(np.isnan(us), -np.inf, us), axis=1), np.nanmax(np.where(np.isnan(go), -np.inf, go), axis=1)
    mu, mg = np.where(np.isfinite(mu), mu, np.nan), np.where(np.isfinite(mg), mg, np.nan)
    return np.column_stack([us, go, mu, mg]).astype(np.float32)


_nref_total = list(range(2 * N_REF))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--workers", type=int, default=4)
    ap_.add_argument("--n-boot", type=int, default=5000)
    ap_.add_argument("--per-pos", type=int, default=50)
    ap_.add_argument("--quick", action="store_true")
    a = ap_.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    marker = R / "e70_confirmation_done.json"
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    print("Reference compounds (CHECK these against PubChem before using the result):")
    for k, v in REFS.items():
        print(f"   {k}: {v}")

    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    if a.quick:
        r0 = np.random.default_rng(SEED)
        keep_rows = np.r_[np.where(dev["label"] == 1)[0], r0.choice(np.where(dev["label"] == 0)[0], 2500, replace=False)]
        dev = dev.iloc[np.sort(keep_rows)].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)

    # control references: one dev HTS inactive per reference, heavy-atom count within +-2, fixed seed
    rc = np.random.default_rng(SEED)
    inact = [s for s, l in zip(dev["smiles_std"], y) if l == 0 and isinstance(s, str)]
    ctrl = []
    for s in REFS.values():
        ha = Chem.MolFromSmiles(s).GetNumHeavyAtoms()
        for i in rc.permutation(len(inact)):
            m = Chem.MolFromSmiles(inact[i])
            if m is not None and abs(m.GetNumHeavyAtoms() - ha) <= 2 and inact[i] not in ctrl and embed(m, 1)[0] is not None:
                ctrl.append(inact[i])
                break
    print("Control references (dev HTS inactives): " + "; ".join(ctrl))
    all_refs = list(REFS.values()) + ctrl
    global _nref_total
    _nref_total = list(range(len(all_refs)))
    cache_f = R / "e70_feat_cache.pkl"
    cache = {}
    if cache_f.exists():
        c0 = pickle.loads(cache_f.read_bytes())
        if c0.get("refs") == all_refs:
            cache = c0["data"]

    def raw_for(smiles):
        smiles = list(smiles)
        todo = [s for s in dict.fromkeys(smiles) if s not in cache]
        if todo:
            print(f"   3D/pharmacophore features for {len(todo)} compounds ({len(smiles) - len(todo)} cached) ...")
            with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(all_refs,)) as pool_:
                for i, r_ in enumerate(pool_.imap(feat_one, todo, chunksize=32), 1):
                    cache[todo[i - 1]] = r_
                    if i % 5000 == 0:
                        print(f"      {i} / {len(todo)}")
            cache_f.write_bytes(pickle.dumps({"refs": all_refs, "data": cache}))
        return np.array([cache[s] for s in smiles], np.float32)

    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    Xc2 = matrix(counts, desc, keep)
    raw_dev = raw_for(dev["smiles_std"])
    Pd, Kd = block(raw_dev, 0), block(raw_dev, N_REF)
    print(f"Dev: C2 features {Xc2.shape[1]}, similarity block {Pd.shape[1]} (missing {np.isnan(Pd).mean():.3f}), control block {Kd.shape[1]}")
    X_cp, X_ck = np.hstack([Xc2, Pd]), np.hstack([Xc2, Kd])
    m_c2, m_cp, m_ck = fit(Xc2, y, par), fit(X_cp, y, par), fit(X_ck, y, par)
    lg = lambda m, X_: logit(m.predict_proba(X_)[:, 1])
    print("Fitted C2, CP, CK")

    from train_hts_models import compute_features

    def score(smiles):
        smiles = list(smiles)
        cc, dd = compute_features(smiles, a.workers)
        Xs = matrix(cc, dd, keep)
        rw = raw_for(smiles)
        Pb, Kb = block(rw, 0), block(rw, N_REF)
        return {"C2": lg(m_c2, Xs), "CP": lg(m_cp, np.hstack([Xs, Pb])), "CK": lg(m_ck, np.hstack([Xs, Kb])),
                "Pshape": np.nan_to_num(Pb[:, 6], nan=-1.0), "Pphar": np.nan_to_num(Pb[:, 7], nan=-1.0)}, rw

    # ---------------- pools, B0 ----------------
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm = props(pool)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi_: b0.decision_function(scal.transform(props(list(smi_))))
    b_pool = b0s(pool)
    keys = ["C2", "CP", "CK", "Pshape", "Pphar"]

    def evaluate(name, pos, labels, idx_all, near_mask=None):
        """returns per-positive shares and a summary over idx_all; decoys scored lazily (only the own decoys)."""
        own, _ = build_decoys(pos, pool, pm, a.per_pos)
        needed = sorted({int(j) for o in own.values() for j in o})
        S_pos, rw = score(pos)
        S_dec, _ = score([pool[j] for j in needed])
        loc = {j: i for i, j in enumerate(needed)}
        per = {k: np.array([share(S_pos[k][i], S_dec[k][[loc[j] for j in own[i]]]) for i in range(len(pos))]) for k in keys}
        bp = b0s(pos)
        per["B0"] = np.array([share(bp[i], b_pool[own[i]]) for i in range(len(pos))])
        return per, rw

    def summarize(name, per, labels, idx):
        r = {k: cw_mean(per[k], labels, idx) for k in keys + ["B0"]}
        for nm, v, w in (("CP-C2", "CP", "C2"), ("CP-CK", "CP", "CK"), ("CK-C2", "CK", "C2")):
            r[nm] = cw_mean(per[v] - per[w], labels, idx)
            r[nm + "_ci"] = boot(per[v], labels, idx, a.n_boot, rng, w=per[w])
        r["b0_plain"] = float(per["B0"][idx].mean())
        print(f"{name:26s} n {len(idx):3d} series {len(np.unique(labels[idx])):2d}  C2 {r['C2']:.3f}  CP {r['CP']:.3f}  CK {r['CK']:.3f}  B0 {r['B0']:.3f} (plain {r['b0_plain']:.3f})   alone: shape {r['Pshape']:.3f}, pharm {r['Pphar']:.3f}")
        print(f"{'':26s} CP-C2 {r['CP-C2']:+.3f} [{r['CP-C2_ci'][0]:+.3f}, {r['CP-C2_ci'][1]:+.3f}]   CP-CK {r['CP-CK']:+.3f} [{r['CP-CK_ci'][0]:+.3f}, {r['CP-CK_ci'][1]:+.3f}]   CK-C2 {r['CK-C2']:+.3f} [{r['CK-C2_ci'][0]:+.3f}, {r['CK-C2_ci'][1]:+.3f}]")
        return r

    # ---------------- Icagen ----------------
    print("\n== DEVELOPMENT: Icagen ==")
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    lab_ic, _ = butina(ic)
    per, rw_ic = evaluate("Icagen", ic, lab_ic, None)
    allidx = np.arange(len(ic))
    res = summarize("Icagen", per, lab_ic, allidx)
    match_ok = res["b0_plain"] <= 0.58
    print(f"Matching check: B0 plain {res['b0_plain']:.3f} (<= 0.58): {'ok' if match_ok else 'FAILED, no verdict'}")
    ga = match_ok and res["CP-C2"] >= 0.03 and res["CP-C2_ci"][0] > 0
    gb = match_ok and res["CP-CK"] >= 0.02 and res["CP-CK_ci"][0] > 0

    # gate (e): distant chemotypes
    tmax = np.nanmax(rw_ic[:, 2 * len(all_refs):], axis=1)
    far, near = np.where(tmax < 0.35)[0], np.where(tmax >= 0.35)[0]
    print(f"\nIcagen positives by max Morgan-2 Tanimoto to the three references: distant (< 0.35) {len(far)}, near {len(near)}")
    out = {"icagen": res, "n_far": int(len(far)), "n_near": int(len(near))}
    if len(far) >= 20:
        rf = summarize("Icagen DISTANT", per, lab_ic, far)
        out["icagen_far"] = rf
        ge = rf["CP-C2"] > 0
    else:
        ge = False
        print("   fewer than 20 distant positives: gate (e) cannot be evaluated and counts as FAIL (declared)")
    if len(near) >= 5:
        out["icagen_near"] = summarize("Icagen NEAR (reported)", per, lab_ic, near)

    # ---------------- gate (c) ----------------
    print("\n== gate (c): dev HTS out-of-fold ==")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    o_c2, o_cp = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Xc2, y, groups):
        o_c2[te] = lg(fit(Xc2[tr], y[tr], par), Xc2[te])
        o_cp[te] = lg(fit(X_cp[tr], y[tr], par), X_cp[te])
    a_c, a_p = roc_auc_score(y, o_c2), roc_auc_score(y, o_cp)
    gc = (a_p - a_c) >= -0.01
    alone = {nm: float(roc_auc_score(y, np.nan_to_num(Pd[:, j], nan=-1.0))) for nm, j in (("shape_max", 6), ("pharm_max", 7))}
    print(f"OOF pooled AUC: C2 {a_c:.3f}, CP {a_p:.3f}, CP - C2 {a_p - a_c:+.3f}.  Label-free similarity alone, AUC on dev HTS: shape {alone['shape_max']:.3f}, pharm {alone['pharm_max']:.3f} (0.5 = none)")
    out["oof"] = {"c2": a_c, "cp": a_p, "alone_auc": alone}
    print(f"\nGates: (a) {'PASS' if ga else 'FAIL'}; (b) {'PASS' if gb else 'FAIL'}; (c) {'PASS' if gc else 'FAIL'}; (e) {'PASS' if ge else 'FAIL'}")
    out["gates"] = {"a": bool(ga), "b": bool(gb), "c": bool(gc), "e": bool(ge)}

    def finish(v):
        print(f"\n== PRE-DECLARED READING (E70) == {v}")
        out["verdict"] = v
        (R / "ref_similarity_eval.json").write_text(json.dumps(out, indent=2, default=float))

    if not (ga and gb and gc and ge):
        return finish("REJECTED: plain C2 stays (gates a, b, c, e not all passed; Angelini sets NOT used)" if match_ok else "NO VERDICT (matching inadequate); Angelini sets NOT used")
    if a.quick:
        print("--quick: confirmation skipped.")
        return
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
    per2, _ = evaluate("Angelini", pos, labels, None)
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
        gd = pooled["CP-C2"] > 0 and pooled["CP-CK"] > 0
        v = "ACCEPTED as a computational result (all gates passed); Angelini chemistry only" if gd else "REJECTED: the confirmation contradicts (d); plain C2 stays"
    else:
        v = "NO VERDICT on (d): no Angelini set passed matching; CP NOT accepted, plain C2 stays"
    marker.write_text(json.dumps({"done": True}))
    finish(v)
    print("Statement: Angelini sets are close analogues of one another (E44 limit); not a cross-company statement.")


if __name__ == "__main__":
    main()
