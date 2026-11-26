#!/usr/bin/env python
"""
E174 (declared in docs/experiment_log.md BEFORE it is run): idea 4 revisited. Do the MEASURED inactives from the papers (hand-extracted files e75, e75b, e75c, e77a, e77b, e81, e112b_trainable, e166, e167, e171; Knopp excluded: locked set) improve the ranking of ACTIVE vs INACTIVE members of a series that the model has not seen?
Pool S: all A/I rows of those files (opener/inactive of e112b mapped to A/I; grey X dropped), standardised, unique by key14 (conflicting labels dropped), rows whose key14 is in the dev HTS dropped. Evaluation units = sources with >= 3 A and >= 3 I after that. Leave-one-source-out: for each held-out source, AUC of A vs I.
Arms (all on dev HTS + E116 construction): W1 = dev + 238 potent literature rows (weight 1.0; the adopted recipe); WA = W1 + the ACTIVE rows of the other sources (weight 1.0, 20 matched MEDCHEM negatives each); WAI1 = WA + the INACTIVE rows of the other sources as label 0 at weight 1; WAI5 = the same at weight 5. Primary leakage rule: every training piece (literature rows, other-source rows) with Tanimoto >= 0.45 to any held-out compound is removed, and identical key14 always. Secondary (descriptive): only identical key14 removed (siblings from other papers allowed).
Summary = mean over held-out sources of within-source AUC; bootstrap over sources 5,000.
Gate (fixed now, primary rule): INACTIVES HELP if WAIw - WA >= +0.05 with lower bound > 0; INACTIVES HARM if <= -0.05 with upper bound < 0; otherwise NO GAIN (w in {1, 5}). Also reported: WA - W1 (value of extra actives), per source AUC, the number of eligible sources and of A/I rows. An arm that HELPS only becomes eligible for the dev-HTS gate (c) and a transfer cw-AUC check before any adoption.
Predictions: NO GAIN ~75 % (E50 rejected, E126/E126b neutral: the extra rows are swamped by 36,000 dev rows and the held-out series is new); HELP ~15 %; HARM ~10 %; baseline W1 mean within-source AUC about 0.5 (0.4-0.6) ~80 %.
Limits: about 10-15 sources, each with few inactives -> very wide intervals; labels from different assays; within-source AUC measures ranking inside a series, which is not the generalisation AUC of the locked-set goal; nothing is adopted or saved by this script.
Usage: python scripts\\e174_idea4_inactives_test.py [--workers 8] [--n-boot 5000]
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


    # ================= E174 =================
    from e133_overlap_audit import key14
    PFILES = ["e75_compounds.csv", "e75b_ml213_compounds.csv", "e75c_hernandez_compounds.csv", "e77a_liu_compounds.csv",
             "e77b_amato_compounds.csv", "e81_musella_compounds.csv", "e112b_trainable.csv",
             "e166_new_paper_compounds.csv", "e167_new_paper_compounds_2.csv", "e171_wang_grtx_rows.csv"]
    MAP = {"A": "A", "opener": "A", "I": "I", "inactive": "I"}
    devkeys = {k for k in (key14(s_) for s_ in dev["smiles_std"].dropna().unique()) if k}
    seen, conflict, pool = {}, set(), []
    for f_ in PFILES:
        p_ = R / f_
        if not p_.exists():
            print("missing", f_)
            continue
        t_ = pd.read_csv(p_, dtype=str, keep_default_na=False)
        for _, r_ in t_.iterrows():
            lab = MAP.get(r_["label"])
            m_ = standardize(r_["smiles"]) if lab and r_["smiles"] else None
            if m_ is None:
                continue
            sm_ = Chem.MolToSmiles(m_)
            k_ = key14(sm_)
            if not k_ or k_ in devkeys:
                continue
            if k_ in seen:
                if seen[k_][1] != lab:
                    conflict.add(k_)
                continue
            seen[k_] = (sm_, lab, str(r_.get("source", f_)))
    pool = [(k_, v[0], v[1], v[2]) for k_, v in seen.items() if k_ not in conflict]
    S = pd.DataFrame(pool, columns=["key", "smiles", "label", "src"])
    cnt = S.groupby("src")["label"].value_counts().unstack(fill_value=0)
    for c_ in ("A", "I"):
        if c_ not in cnt:
            cnt[c_] = 0
    elig = [s_ for s_ in cnt.index if cnt.loc[s_, "A"] >= 3 and cnt.loc[s_, "I"] >= 3]
    print(f"pool: {len(S)} unique rows ({int((S.label == 'A').sum())} A, {int((S.label == 'I').sum())} I), conflicts dropped {len(conflict)}; eligible sources {len(elig)}")
    print(cnt.loc[elig].to_string())
    XS = feats(list(S["smiles"]))
    sfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in S["smiles"]]
    litfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in lit]
    litkeys = [key14(s_) for s_ in lit]

    def block_u(smis, Xp):
        zp, bp = sc_all.transform(props(smis)), b0s(smis)
        negs, _ = match_idx(zp, z_med, med_b, bp, 20, 200, np.ones(len(med), bool))
        nidx = np.concatenate([negs[i] for i in range(len(smis))])
        return vstack(Xp, Xmed[nidx]), np.r_[np.ones(Xp.shape[0], int), np.zeros(len(nidx), int)]

    def train_mix(parts):
        Xa = addcol(X, np.zeros(len(y)))
        ya, sw = y.copy(), np.ones(len(y))
        for (Xb_, yb_), w_ in parts:
            Xa = vstack(Xa, addcol(Xb_, np.ones(Xb_.shape[0])))
            ya = np.concatenate([ya, yb_])
            sw = np.r_[sw, np.full(Xb_.shape[0], w_)]
        m = clone(base).fit(Xa, ya, sample_weight=sw)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    ARMS = ("W1", "WA", "WAI1", "WAI5")
    out = {}
    for rule, thr in (("primary 0.45", 0.45), ("secondary identical-key only", 1.01)):
        auc = {a_: [] for a_ in ARMS}
        for s_ in elig:
            h = np.where(S["src"] == s_)[0]
            hk = set(S["key"].iloc[h])
            hfp = [sfp[i] for i in h]
            ok_lit = np.array([litkeys[i] not in hk and max(DataStructs.BulkTanimotoSimilarity(litfp[i], hfp)) < thr for i in range(len(lit))])
            oth = np.array([i for i in range(len(S)) if S["src"].iloc[i] != s_ and S["key"].iloc[i] not in hk
                            and max(DataStructs.BulkTanimotoSimilarity(sfp[i], hfp)) < thr], int)
            oA = oth[(S["label"].iloc[oth] == "A").to_numpy()] if len(oth) else oth
            oI = oth[(S["label"].iloc[oth] == "I").to_numpy()] if len(oth) else oth
            li = np.where(ok_lit)[0]
            bl = block_u([lit[i] for i in li], Xlit[li])
            parts = {"W1": [(bl, 1.0)]}
            if len(oA):
                bA = block_u([S["smiles"].iloc[i] for i in oA], XS[oA])
                parts["WA"] = parts["W1"] + [(bA, 1.0)]
            else:
                parts["WA"] = parts["W1"]
            for nm_, w_ in (("WAI1", 1.0), ("WAI5", 5.0)):
                parts[nm_] = parts["WA"] + ([((XS[oI], np.zeros(len(oI), int)), w_)] if len(oI) else [])
            yh = (S["label"].iloc[h] == "A").to_numpy().astype(int)
            row = []
            for a_ in ARMS:
                sc_ = train_mix(parts[a_])(XS[h])
                auc[a_].append(roc_auc_score(yh, sc_))
                row.append(f"{a_} {auc[a_][-1]:.3f}")
            print(f"[{rule}] {s_:32s} A={int(yh.sum()):2d} I={int(len(yh) - yh.sum()):2d} lit kept {len(li)}, other A {len(oA)} I {len(oI)} | " + "  ".join(row), flush=True)
        A_ = {a_: np.array(v) for a_, v in auc.items()}
        rng2 = np.random.default_rng(SEED)
        print(f"\n[{rule}] mean within-source AUC over {len(elig)} sources: " + "  ".join(f"{a_} {A_[a_].mean():.3f}" for a_ in ARMS))
        res = {}
        for a_, b_ in (("WA", "W1"), ("WAI1", "WA"), ("WAI5", "WA")):
            d_ = A_[a_] - A_[b_]
            bs = np.array([d_[rng2.integers(0, len(d_), len(d_))].mean() for _ in range(a.n_boot)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[f"{a_}-{b_}"] = (float(d_.mean()), float(lo), float(hi))
            print(f"  {a_} - {b_} = {d_.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        out[rule] = res
    prim = out["primary 0.45"]
    rd = {}
    for k_ in ("WAI1-WA", "WAI5-WA"):
        d_, lo, hi = prim[k_]
        rd[k_] = "INACTIVES HELP (eligible for gate (c))" if (d_ >= 0.05 and lo > 0) else ("INACTIVES HARM" if (d_ <= -0.05 and hi < 0) else "NO GAIN")
    print(f"\nREADING (as declared, primary rule): weight 1: {rd['WAI1-WA']}; weight 5: {rd['WAI5-WA']}")
    (R / "e174_result.json").write_text(json.dumps(dict(reading=rd, out=out, n_sources=len(elig)), default=float, indent=1))


if __name__ == "__main__":
    main()
