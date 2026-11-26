#!/usr/bin/env python
"""
E168 (declared in docs/experiment_log.md BEFORE it is run): PRE-REGISTERED test of literature weight 1.0 vs 0.3 on FRESH positives (remember-list 19), and a fresh-positive check of W vs BASE.
Fresh positives = the 58 usable ACTIVE rows of the E166 audit (NEW to dev HTS, ChEMBL and the hand-extracted literature files, not guarded): Bock 2019 24, HN37 9, Ostacolo 2020 18, Zhang 2025 7. They are NEVER trained on in this script. Inactive usable rows (38) are used only descriptively.
Design: E161 machinery (same dev HTS, 238 ChEMBL literature rows, MEDCHEM negatives, matched MLSMR decoys). Models are fitted ONCE on dev + all literature rows: BASE, W at literature weight 0.3 (adopted), 0.5 (descriptive), 1.0 (the pre-registered arm). Score of a fresh positive = share of its 50 property-matched MLSMR decoys (E161 rule, caliper 0.10) scored below it; cw-AUC = equal weight per Butina (0.60) group among the 58, cluster bootstrap 5,000.
Gates (fixed now): (1) WEIGHT 1.0 ADOPTED if W1.0 - W0.3 >= +0.02 with lower bound > 0 on all evaluable fresh positives; otherwise KEEP 0.3. (2) Fresh-positive confirmation of W: W0.3 - BASE lower bound > 0 -> CONFIRMED, else NOT CONFIRMED. INCONCLUSIVE if the matching check fails (plain B0 outside 0.42-0.58 or > 30 % off-support). Secondary, descriptive only: the same differences on the subset with max Tanimoto to the 238 literature rows < 0.45 (transfer-like); per-source cw-AUC; within-source ACTIVE vs INACTIVE AUC (Bock, HN37, Ostacolo) for BASE/W0.3/W1.0.
Predictions: KEEP 0.3 ~70 % (few groups, about 6-8, wide intervals); W0.3 - BASE CONFIRMED ~80 % (the new series are retigabine-like or amide-like and close to training rows); within-source A vs I AUC above 0.6 for W in 2 of 3 sources ~55 %.
Limits: about 6-8 groups -> low power; Bock/HN37/Ostacolo labels are lower-confidence than EC50 labels (see log); several series are close to ChEMBL rows (Bock max Tanimoto 0.9), so this is not pure scaffold transfer; nothing is adopted by this script (single W, not bagged).
Usage: python scripts\\e168_fresh_positive_weight_test.py [--workers 8] [--n-boot 5000]
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import FILES, addcol, load_smiles, vstack
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from loco_company_eval import match_idx
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
TH = 0.45


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--drop-borderline", action="store_true")
    ap.add_argument("--source", choices=["chembl", "e112b"], default="chembl")
    ap.add_argument("--caliper", type=float, default=0.10)
    a = ap.parse_args()
    ensure_directories()
    sfx = "_e116_" + a.source + ("_noborderline" if a.drop_borderline else "")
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
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi: b0.decision_function(scal.transform(props(list(smi))))

    # ---- frozen patent sets: guard only ----
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    icagen = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    ang = []
    for n_, f in FILES.items():
        ang += load_smiles(R / f)
    bh_path = R / "e54_s4_parsed_novel.csv"
    if bh_path.exists():
        bio = load_smiles(bh_path)
    else:
        d = pd.read_csv(R / "e54_s4_parsed.csv", dtype=str, keep_default_na=False)
        d = d[pd.to_numeric(d["ec50_uM"], errors="coerce") <= 1.0]
        bio = [s for s in d["smiles"] if Chem.MolFromSmiles(s) is not None]
    pat_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in icagen + ang + bio]

    # ---- literature positives (E112b) ----
    bmk = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    if a.source == "chembl":
        tab = bmk[bmk["class"] == "opener_potent"].copy()
        tab["family"] = "chembl"
    else:
        tab = pd.read_csv(R / "e112b_trainable.csv")
        tab = tab[tab["label"] == "opener"].copy()
        if a.drop_borderline:
            tab = tab[tab["borderline"].astype(int) == 0]
    ik, lit, fam = set(), [], []
    for s, fm in zip(tab["smiles"], tab["family"]):
        m_ = standardize(s)
        if m_ is None:
            continue
        k = MolToInchiKey(m_)[:14]
        if k in ik:
            continue
        ik.add(k)
        lit.append(Chem.MolToSmiles(m_))
        fam.append(fm)
    n_unique = len(lit)
    keepm = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), pat_fp)) < 0.70 for s in lit])
    lit = [s for s, k_ in zip(lit, keepm) if k_]
    fam = np.array([f for f, k_ in zip(fam, keepm) if k_])
    pot = tab
    print(f"E112c positives {len(pot)}, unique {n_unique}, kept after removing >= 0.70 to patent sets {len(lit)}; drop_borderline={a.drop_borderline}")
    lab_all, lfp = butina(lit, 0.60)
    nclus = len(np.unique(lab_all))
    print(f"chemotype groups (Butina 0.60): {nclus}; largest {np.bincount(lab_all).max()}")
    fold_of = np.zeros(len(lit), int)
    a.folds = min(a.folds, nclus)
    for f_, (_, te) in enumerate(GroupKFold(a.folds).split(np.zeros(len(lit)), groups=lab_all)):
        fold_of[te] = f_
    print("fold sizes:", [int((fold_of == f_).sum()) for f_ in range(a.folds)])

    # ---- pools (as E66) ----
    mls = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            mls.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    mls = list(dict.fromkeys(mls + locked))
    raw = pd.read_csv(P / "e63_medchem_pool.csv")
    hts_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    bm_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in bmk["smiles"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    guard = hts_fp + bm_fp + pat_fp
    med = []
    for s in raw["smiles"].dropna():
        m_ = standardize(s)
        if m_ is None or not (12 <= m_.GetNumHeavyAtoms() <= 50):
            continue
        if max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), guard)) >= 0.50:
            continue
        med.append(Chem.MolToSmiles(m_))
    med = list(dict.fromkeys(med))
    print(f"MLSMR pool {len(mls)}, MEDCHEM pool {len(med)}")
    mls_props, med_props = props(mls), props(med)
    mls_b, med_b = b0s(mls), b0s(med)
    mc, md = compute_features(mls, a.workers)
    Xmls = matrix(mc, md, keep)
    mc, md = compute_features(med, a.workers)
    Xmed = matrix(mc, md, keep)
    sc_all = StandardScaler().fit(np.vstack([props(lit), mls_props, med_props]))
    z_med, z_mls = sc_all.transform(med_props), sc_all.transform(mls_props)

    def feats(smiles):
        cc, dd = compute_features(list(smiles), a.workers)
        return matrix(cc, dd, keep)

    Xlit = feats(lit)

    def block(idx, kind, seed=0):
        ext = [lit[i] for i in idx]
        zp, bp = sc_all.transform(props(ext)), b0s(ext)
        avail = np.ones(len(med), bool)
        if kind == "CTRL":
            r = np.random.default_rng(SEED + 7 * seed)
            pseudo, avail = match_idx(zp, z_med, med_b, bp, 1, 20, avail, rng=r, random_top=20)
            pidx = np.array([pseudo[i][0] for i in range(len(ext))])
            Xp, bz, bbp = Xmed[pidx], z_med[pidx], med_b[pidx]
        else:
            Xp, bz, bbp = Xlit[idx], zp, bp
        if kind == "L1":
            return Xp, np.ones(Xp.shape[0], int)
        negs, _ = match_idx(bz, z_med, med_b, bbp, 20, 200, avail)
        nidx = np.concatenate([negs[i] for i in range(len(bz))])
        return vstack(Xp, Xmed[nidx]), np.r_[np.ones(Xp.shape[0], int), np.zeros(len(nidx), int)]

    def train(Xb, yb):
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
        m = fit(Xa, np.concatenate([y, yb]), par)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    base = fit(X, y, par)
    base_pool = base.predict_proba(Xmls)[:, 1]

    # preflight: the weighted / ChEMBL-only arms rebuild the estimator with sklearn.clone(base); stop early if that does not work for this model type
    try:
        _t = clone(base).fit(X[:300], y[:300] if len(set(y[:300])) > 1 else y[:300], sample_weight=np.ones(300))
        _t.predict_proba(X[:5])
    except Exception as e_:
        raise SystemExit(f"PREFLIGHT FAILED: base model cannot be cloned/fitted with sample_weight ({type(base).__name__}: {e_}). Send this message; do not run further.")
    print(f"preflight ok: {type(base).__name__} clones and accepts sample_weight")
    WLIT = 0.3
    BLENDS = {"S25": 0.25, "S50": 0.50}

    def train_w(Xb, yb, w=WLIT):
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
        sw = np.r_[np.ones(len(y)), np.full(Xb.shape[0], w)]
        m = clone(base).fit(Xa, np.concatenate([y, yb]), sample_weight=sw)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]


    # ================= E168: fresh positives =================
    aud = pd.read_csv(R / "e166_audit_rows.csv", dtype=str, keep_default_na=False)
    aud = aud[aud["usable"].str.lower() == "true"]
    cat = pd.concat([pd.read_csv(R / f, dtype=str, keep_default_na=False) for f in ("e166_new_paper_compounds.csv", "e167_new_paper_compounds_2.csv")])
    cat = cat.merge(aud[["source", "compound"]], on=["source", "compound"], how="inner")
    rows_, smis_ = [], []
    for _, r_ in cat.iterrows():
        m_ = standardize(r_["smiles"])
        if m_ is None:
            continue
        rows_.append((r_["source"], r_["compound"], r_["label"]))
        smis_.append(Chem.MolToSmiles(m_))
    nd = pd.DataFrame(rows_, columns=["source", "compound", "label"])
    nd["smiles"] = smis_
    isA = (nd["label"] == "A").to_numpy()
    pos = nd[isA].reset_index(drop=True)
    print(f"fresh positives {len(pos)}, usable inactives {int((~isA).sum())}")
    labp, _ = butina(list(pos["smiles"]), 0.60)
    labp = np.asarray(labp)
    print(f"groups among fresh positives: {len(np.unique(labp))}; sizes {sorted(np.bincount(labp).tolist(), reverse=True)}")
    litfp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in lit]
    pos["max_sim_lit"] = [max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), litfp)) for s in pos["smiles"]]
    Xp_ = feats(list(pos["smiles"]))
    zp_, bp_ = sc_all.transform(props(list(pos["smiles"]))), b0s(list(pos["smiles"]))
    own = []
    for j in range(len(pos)):
        cand = np.where(np.abs(mls_b - bp_[j]) <= a.caliper * mls_b.std())[0]
        own.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zp_[j], axis=1))[:50]])
    valid = np.array([o is not None for o in own])
    shares = lambda sc, ps: np.array([share(sc[j], ps[own[j]]) if own[j] is not None else np.nan for j in range(len(pos))])
    blkA = block(np.arange(len(lit)), "L2")
    WG = (0.3, 0.5, 1.0)
    models = {w_: train_w(*blkA, w=w_) for w_ in WG}
    per = {"BASE": shares(base.predict_proba(Xp_)[:, 1], base_pool), "B0": shares(b0s(list(pos["smiles"])), mls_b)}
    for w_ in WG:
        f_ = models[w_]
        per[f"W{w_:g}"] = shares(f_(Xp_), f_(Xmls))
    idx = np.where(valid)[0]
    n_off = len(pos) - len(idx)
    b0p = float(per["B0"][idx].mean())
    ok = (0.42 <= b0p <= 0.58) and n_off / len(pos) <= 0.30
    print(f"off-support {n_off} of {len(pos)}; matching check B0 plain {b0p:.3f}: {'ok' if ok else 'FAILED / INCONCLUSIVE'}")
    rng2 = np.random.default_rng(SEED)
    keys = ["BASE", "W0.3", "W0.5", "W1"]
    cw = {k: cw_mean(per[k], labp, idx) for k in keys}
    print("cw-AUC all: " + "  ".join(f"{k} {cw[k]:.3f}" for k in keys))
    res = {}
    def diff(a_, b_, ii):
        d = cw_mean(per[a_] - per[b_], labp, ii)
        ci = boot(per[a_], labp, ii, a.n_boot, rng2, w=per[b_])
        return d, ci
    for a_, b_ in (("W1", "W0.3"), ("W0.3", "BASE"), ("W0.5", "W0.3"), ("W1", "BASE")):
        d, ci = diff(a_, b_, idx)
        res[f"{a_}-{b_}"] = (d, ci)
        print(f"  {a_} - {b_} = {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    sub = idx[pos["max_sim_lit"].to_numpy()[idx] < 0.45]
    print(f"\nsubset max Tanimoto to literature rows < 0.45: {len(sub)} positives in {len(np.unique(labp[sub]))} groups")
    if len(np.unique(labp[sub])) >= 2:
        print("  cw-AUC: " + "  ".join(f"{k} {cw_mean(per[k], labp, sub):.3f}" for k in keys))
        for a_, b_ in (("W1", "W0.3"), ("W0.3", "BASE")):
            d, ci = diff(a_, b_, sub)
            print(f"  {a_} - {b_} = {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    print("\nper source (cw-AUC; positives):")
    for s_ in pos["source"].unique():
        ii = idx[(pos["source"].to_numpy()[idx] == s_)]
        print(f"  {s_:28s} n={len(ii):3d} " + "  ".join(f"{k} {cw_mean(per[k], labp, ii):.3f}" for k in keys))
    # within-source ACTIVE vs INACTIVE (descriptive)
    Xn_ = feats(list(nd["smiles"]))
    raw = {"BASE": base.predict_proba(Xn_)[:, 1], "W0.3": models[0.3](Xn_), "W1": models[1.0](Xn_)}
    print("\nwithin-source ACTIVE vs INACTIVE AUC (descriptive):")
    for s_ in nd["source"].unique():
        mk = (nd["source"] == s_).to_numpy()
        yy = isA[mk].astype(int)
        if 0 < yy.sum() < len(yy):
            print(f"  {s_:28s} A={int(yy.sum())} I={int(len(yy) - yy.sum())} " + "  ".join(f"{k} {roc_auc_score(yy, v[mk]):.3f}" for k, v in raw.items()))
    d10, ci10 = res["W1-W0.3"]
    dWB, ciWB = res["W0.3-BASE"]
    if not ok:
        r1 = r2 = "INCONCLUSIVE"
    else:
        r1 = "WEIGHT 1.0 ADOPTED" if (d10 >= 0.02 and ci10[0] > 0) else "KEEP 0.3"
        r2 = "W CONFIRMED" if ciWB[0] > 0 else "W NOT CONFIRMED"
    print(f"\nREADING (as declared): {r1}; {r2}")
    (R / "e168_result.json").write_text(json.dumps(dict(weight=r1, confirm=r2, cw=cw, res=res), default=float, indent=1))
    out = pos.copy()
    for k in per:
        out[k] = per[k]
    out["group"] = labp
    out.to_csv(R / "e168_rows.csv", index=False)


if __name__ == "__main__":
    main()
