#!/usr/bin/env python
"""E196 (declared in docs/experiment_log.md BEFORE it is run): does BAGGED W under C hold? Dev-only leave-one-family-out over the 23 families (the 22 of E193 + Simcere WO2014048165, burned in E195).
Per family (training = all other company groups minus compounds >= 0.70 to the family, as E193): single W, 8-member bagged W (stratified bootstrap, seeds SEED + 700 + i, the production recipe of E175), and the arm C (nested leave-one-company-out logistic meta-model, E193 recipe) built on each W input:
  Cs = single W + 5-subsample u (E193 C);  Cb = bagged W + 5-subsample u;  Cbu = bagged W + the bag's own member disagreement as u.
Gates (declared): G1 mean(Cb - Cs) >= -0.005 over the evaluable families; G2 worst family Cb - Cs >= -0.03; G3 mean(Wb - Ws) >= -0.005; G4 (support for C at bag level, informative set Wb < 0.90): mean(Cb - Wb) >= +0.02, family-bootstrap 95 % lower bound > 0, worst Cb - Wb over all evaluable > -0.05.
Reading: G1 and G2 and G3 pass -> the production C is built on bagged-W features (u from the bag if mean(Cbu - Cb) >= -0.005 and worst >= -0.03, else 5-subsample u); otherwise the production C uses single-W features. G4 failing weakens C (reported) but does not change the construction. Writes reports\\e196_result.json, e196_table.csv, e196_pass1_cache.pkl.
Usage: python scripts\\e196_bagw_under_c.py --workers 8   (pass 1 is about 14 W fits per family; one job at a time)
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
    ap.add_argument("--assign", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--drop-borderline", action="store_true")
    ap.add_argument("--source", choices=["chembl", "e112b"], default="chembl")
    ap.add_argument("--caliper", type=float, default=0.10)
    ap.add_argument("--score-locked", action="store_true")
    ap.add_argument("--layers", default="AB")
    ap.add_argument("--min-pos", type=int, default=8)
    ap.add_argument("--a-repeats", type=int, default=5)
    ap.add_argument("--only", default="")
    ap.add_argument("--mode", choices=["locked", "dev"], default="dev")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--force-rescore", action="store_true")
    ap.add_argument("--merge-angelini", action="store_true", default=True)
    a = ap.parse_args()
    ensure_directories()
    if (DIRS["reports"] / "e196_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e196_result.json exists: E196 already ran (--force-rescore needs a logged reason)")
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
    # ---- E169: the 58 fresh actives (E166 usable) join the literature block, same E116 guard (>= 0.70 to patent sets removed) ----
    aud = pd.read_csv(R / "e166_audit_rows.csv", dtype=str, keep_default_na=False)
    aud = aud[(aud["usable"].str.lower() == "true") & (aud["label"] == "A")]
    cat = pd.concat([pd.read_csv(R / f_, dtype=str, keep_default_na=False) for f_ in ("e166_new_paper_compounds.csv", "e167_new_paper_compounds_2.csv", "e171_wang_grtx_rows.csv")])
    cat = cat.merge(aud[["source", "compound"]], on=["source", "compound"], how="inner")
    n_fresh = 0
    for s_, src_n in zip(cat["smiles"], cat["source"]):
        m_ = standardize(s_)
        if m_ is None:
            continue
        sm_ = Chem.MolToSmiles(m_)
        if sm_ in lit or max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), pat_fp)) >= 0.70:
            continue
        lit.append(sm_)
        fam = np.append(fam, src_n)
        n_fresh += 1
    print(f"fresh actives appended to the literature block: {n_fresh} (literature rows now {len(lit)})")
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

    import re
    # ---------------- pool: literature + patents ----------------
    n_chembl = len(lit) - n_fresh
    pool = list(lit)
    famv = [None] * len(pool)
    ctype = ["paper"] * len(pool)
    cl = np.asarray(butina(pool[:n_chembl], 0.60)[0])
    cnt = np.bincount(cl)
    for i in range(n_chembl):
        famv[i] = f"chembl_g{cl[i]}" if cnt[cl[i]] >= a.min_pos else "chembl_small"
        ctype[i] = "chembl"
    for i in range(n_chembl, len(pool)):
        famv[i] = "paper_" + re.sub(r"[^A-Za-z0-9]+", "_", str(fam[i]))
    seen = {MolToInchiKey(Chem.MolFromSmiles(s_))[:14] for s_ in pool}

    def add(name, smiles, kind):
        k_ = 0
        for s_ in smiles:
            m_ = standardize(s_)
            if m_ is None:
                continue
            ik_ = MolToInchiKey(m_)[:14]
            if ik_ in seen:
                continue
            seen.add(ik_)
            pool.append(Chem.MolToSmiles(m_))
            famv.append(name)
            ctype.append(kind)
            k_ += 1
        print(f"  added {name}: {k_} new rows")

    add("Icagen", icagen, "patent")
    for n_, f_ in FILES.items():
        add("Angelini" if a.merge_angelini else "Angelini_" + str(n_), load_smiles(R / f_), "patent")
    add("Biohaven", bio, "patent")
    kn_ = pd.read_csv(R / "e172_knopp_patent_rows.csv", dtype=str, keep_default_na=False)
    add("Knopp", list(kn_.loc[kn_["label"] == "A", "smiles"]), "patent")
    LOCKED = [("LOCKED_Biohaven2023", "e187_biohaven_wo2023133256_rows.csv"), ("LOCKED_Zhimeng2022", "e189_zhimeng_us11365181_rows.csv"), ("LOCKED_Hansoh2024", "e190_hansoh_wo2024067819_rows.csv"), ("LOCKED_Biohaven2023b", "e192_biohaven_wo2023164537_rows.csv"), ("LOCKED_Valeant2008", "e191_valeant_us8293911_rows.csv"), ("LOCKED_Legacy", "e186_legacy_patent_rows.csv")]
    # E193: the families scored in E188 are burned as tests and are now development folds (descriptive); Zhimeng's actives are already in the ChEMBL block
    BURNED = [("LOCKED_Biohaven2023", "e187_biohaven_wo2023133256_rows.csv"), ("LOCKED_Hansoh2024", "e190_hansoh_wo2024067819_rows.csv"), ("LOCKED_Biohaven2023b", "e192_biohaven_wo2023164537_rows.csv"), ("LOCKED_Valeant2008", "e191_valeant_us8293911_rows.csv"), ("LOCKED_Legacy", "e186_legacy_patent_rows.csv")]
    for nm_, fn_ in BURNED:
        if not (R / fn_).exists():
            print(f"  burned file missing, skipped: {fn_}")
            continue
        lk_ = pd.read_csv(R / fn_, dtype=str, keep_default_na=False)
        add(nm_, list(lk_.loc[lk_["label"] == "A", "smiles"]), "patent")
    sim_ = pd.read_csv(R / "e195_simcere_wo2014048165_rows.csv", dtype=str, keep_default_na=False)
    add("Simcere2014", list(sim_.loc[sim_["label"] == "A", "smiles"]), "patent")
    n_orig = len(pool)
    famv = np.array(famv)
    ctype = np.array(ctype)
    fc = pd.Series(famv[:n_orig]).value_counts()
    small = set(fc[fc < a.min_pos].index)
    famv = np.array(["SMALL_POOLED" if f_ in small else f_ for f_ in famv])
    ctype = np.array(["mixed" if f_ == "SMALL_POOLED" else t_ for f_, t_ in zip(famv, ctype)])
    print("\nfamilies (positives): " + ", ".join(f"{k} {v}" for k, v in pd.Series(famv).value_counts().items()))
    lit = pool
    Xlit = feats(pool)
    pfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in pool]
    n = len(pool)

    def train_one(idx):
        Xb, yb = block(np.asarray(idx), "L2")
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
        m = fit(Xa, np.concatenate([y, yb]), par)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    from gf_followup_eval import GF
    gf = GF(R, a.workers)
    g_mls = np.asarray(gf(mls), float)
    g_sorted = np.sort(g_mls[np.isfinite(g_mls)])
    pctg = lambda v: (np.searchsorted(g_sorted, v, "left") + np.searchsorted(g_sorted, v, "right")) / (2.0 * len(g_sorted))
    pg_pool = np.where(np.isfinite(g_mls), pctg(g_mls), 0.5)
    def decoys(ids):
        zk, bk = sc_all.transform(props([pool[i] for i in ids])), b0s([pool[i] for i in ids])
        own = []
        for j in range(len(ids)):
            cand = np.where(np.abs(mls_b - bk[j]) <= a.caliper * mls_b.std())[0]
            own.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zk[j], axis=1))[:50]])
        return own

    def shares_of(own, sc, ps):
        return np.array([share(sc[j], ps[own[j]]) if own[j] is not None else np.nan for j in range(len(own))])

    mls_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in mls]


    import pickle
    dpos = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in dev.loc[y == 1, "smiles_std"]]
    rng = np.random.default_rng(SEED)
    groupof = lambda f_: "BIOHAVEN" if f_ in ("Biohaven", "LOCKED_Biohaven2023", "LOCKED_Biohaven2023b") else f_
    grp = np.array([groupof(f_) for f_ in famv])
    bandf = lambda v: np.where(v >= 0.50, "IN", np.where(v >= 0.35, "BORDER", "OUT"))
    lg = lambda p_: np.log(np.clip(p_, 0.005, 0.995) / (1 - np.clip(p_, 0.005, 0.995)))
    print("max-similarity to the dev HTS positives for the pool and the MLSMR set ...", flush=True)
    msh_pool = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], dpos)) for i in range(n)])
    msh_mls = np.array([max(DataStructs.BulkTanimotoSimilarity(fp_, dpos)) for fp_ in mls_fp])

    def pct_of(sorted_ref, v):
        return (np.searchsorted(sorted_ref, v, "left") + np.searchsorted(sorted_ref, v, "right")) / (2.0 * len(sorted_ref))

    def feat_mat(pw, pg, mh, ml, u):
        lw, lgf = lg(pw), lg(pg)
        return np.c_[lw, lgf, mh, ml, u, lw * ml, lgf * (mh - ml)]

    def arms_from(pw, pg, mh, ml, rank_u):
        gA = np.clip(0.5 + (mh - ml) / 0.4, 0.0, 1.0)
        gB = 0.5 * rank_u
        bd = bandf(np.maximum(mh, ml))
        return {"W": pw, "GF": pg, "AVG": 0.5 * pw + 0.5 * pg, "A": (1 - gA) * pw + gA * pg, "B": (1 - gB) * pw + gB * pg,
                "BAND": np.where(bd == "IN", pw, np.where(bd == "BORDER", 0.5 * pw + 0.5 * pg, pg))}

    n_dec = 3000


    lgit = lambda p_: np.log(np.clip(p_, 1e-6, 1 - 1e-6) / (1 - np.clip(p_, 1e-6, 1 - 1e-6)))
    N_BAG = 8

    def fit_models(idx, bag_):
        """bag_=True: 8-member stratified bootstrap bag (strata = source x label, seeds SEED + 700 + i, as E72/E175); bag_=False: one model"""
        Xb, yb = block(np.asarray(idx), "L2")
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
        ya = np.concatenate([y, yb])
        if not bag_:
            return [fit(Xa, ya, par)]
        src_ = np.r_[np.zeros(len(y), int), np.ones(Xb.shape[0], int)]
        strata = [np.where((src_ == s_) & (ya == l_))[0] for s_ in (0, 1) for l_ in (0, 1)]
        ms = []
        for i in range(N_BAG):
            r_ = np.random.default_rng(SEED + 700 + i)
            bi = np.concatenate([r_.choice(ix, len(ix)) for ix in strata if len(ix)])
            ms.append(fit(Xa[bi], ya[bi], par))
        return ms

    def member_logits(ms, Xm):
        Z = addcol(Xm, np.zeros(Xm.shape[0]))
        return np.vstack([lgit(m.predict_proba(Z)[:, 1]) for m in ms])

    def fold_features(ids, tr):
        """pass-1 signals for the compounds ids with training set tr: single W (E193 recipe), 5-subsample u, 8-member bagged W and the bag's own disagreement ub"""
        pred = train_one(tr)
        s_pool = pred(Xmls)
        srt = np.sort(s_pool)
        pws_pool = pct_of(srt, s_pool)
        pws_pos = pct_of(srt, pred(Xlit[ids]))
        mem_pool, mem_pos = [], []
        for _ in range(a.members):
            sub = rng.choice(tr, int(0.8 * len(tr)), replace=False)
            pm = train_one(sub)
            sp_ = pm(Xmls)
            sr_ = np.sort(sp_)
            mem_pool.append(pct_of(sr_, sp_))
            mem_pos.append(pct_of(sr_, pm(Xlit[ids])))
        us_pool, us_pos = np.std(mem_pool, axis=0), np.std(mem_pos, axis=0)
        bag = fit_models(tr, True)
        Lp, Lq = member_logits(bag, Xmls), member_logits(bag, Xlit[ids])
        bm = Lp.mean(axis=0)
        bsrt = np.sort(bm)
        pwb_pool, pwb_pos = pct_of(bsrt, bm), pct_of(bsrt, Lq.mean(axis=0))
        ub_pool = np.std([pct_of(np.sort(Lp[i_]), Lp[i_]) for i_ in range(Lp.shape[0])], axis=0)
        ub_pos = np.std([pct_of(np.sort(Lp[i_]), Lq[i_]) for i_ in range(Lp.shape[0])], axis=0)
        tfp = [pfp[j] for j in tr]
        ml_pool = np.array([max(DataStructs.BulkTanimotoSimilarity(fp_, tfp)) for fp_ in mls_fp])
        ml_pos = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], tfp)) for i in ids])
        g_raw = np.asarray(gf([pool[i] for i in ids]), float)
        pg_pos = np.where(np.isfinite(g_raw), pctg(g_raw), 0.5)
        return dict(pws_pool=pws_pool, pws_pos=pws_pos, us_pool=us_pool, us_pos=us_pos, pwb_pool=pwb_pool, pwb_pos=pwb_pos, ub_pool=ub_pool, ub_pos=ub_pos,
                    ml_pool=ml_pool, ml_pos=ml_pos, pg_pos=pg_pos, mh_pos=msh_pool[ids])

    def variants(ff, dsel):
        """feature blocks for the three W inputs: s = single W + 5-subsample u (E193 C); b = bagged W + 5-subsample u; bu = bagged W + bag disagreement u"""
        spec = {"s": (ff["pws_pool"], ff["pws_pos"], ff["us_pool"], ff["us_pos"]),
                "b": (ff["pwb_pool"], ff["pwb_pos"], ff["us_pool"], ff["us_pos"]),
                "bu": (ff["pwb_pool"], ff["pwb_pos"], ff["ub_pool"], ff["ub_pos"])}
        V = {}
        for k_, (pwp, pwq, up, uq) in spec.items():
            V[k_] = dict(Fp=feat_mat(pwq, ff["pg_pos"], ff["mh_pos"], ff["ml_pos"], uq),
                         Fd=feat_mat(pwp[dsel], pg_pool[dsel], msh_mls[dsel], ff["ml_pool"][dsel], up[dsel]), pw_pos=pwq)
        return V

    def lofo_prep(f_, ids):
        sims = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in ids])) for i in range(n_orig)])
        return np.array([i for i in range(n_orig) if grp[i] != groupof(f_) and sims[i] < 0.70])

    fams = sorted(set(famv[:n_orig]))
    print(f"pass 1: {len(fams)} families, W single + 5 subsample members + 8 bag members each", flush=True)
    old_c = R / "e194_pass1_cache.pkl"
    old_store = pickle.load(open(old_c, "rb")) if old_c.exists() else {}
    store, slim, repro = {}, {}, []
    for f_ in fams:
        ids = np.where(famv[:n_orig] == f_)[0]
        tr = lofo_prep(f_, ids)
        ff = fold_features(ids, tr)
        dsel = rng.choice(len(mls), n_dec, replace=False)
        V = variants(ff, dsel)
        own = decoys(ids)
        idk = np.array([j for j in range(len(ids)) if own[j] is not None])
        b0p = float(np.nanmean(shares_of(own, b0s([pool[i] for i in ids]), mls_b)[idk])) if len(idk) else float("nan")
        evalble = len(idk) >= 0.7 * len(ids) and len(idk) > 0 and 0.42 <= b0p <= 0.58
        lab = np.asarray(butina([pool[i] for i in ids], 0.60)[0]) if len(ids) > 1 else np.zeros(1, int)
        store[f_] = dict(ids=ids, grp=groupof(f_), V=V, dsel=dsel, own=own, idk=idk, lab=lab, evalble=evalble, b0p=b0p,
                         pw_pool={"s": ff["pws_pool"].astype(np.float32), "b": ff["pwb_pool"].astype(np.float32)},
                         u_pool={"s": ff["us_pool"].astype(np.float32), "b": ff["us_pool"].astype(np.float32), "bu": ff["ub_pool"].astype(np.float32)},
                         ml_pool=ff["ml_pool"].astype(np.float32))
        slim[f_] = dict(n=len(ids), grp=groupof(f_), V={k_: dict(Fp=v_["Fp"], Fd=v_["Fd"]) for k_, v_ in V.items()})
        if f_ in old_store and len(old_store[f_]["pw_pos"]) == len(ids):
            repro.append(float(np.abs(old_store[f_]["pw_pos"] - ff["pws_pos"]).mean()))
        print(f"  pass 1 done: {f_:30s} n={len(ids):3d} evaluable={evalble}", flush=True)
    pickle.dump(slim, open(R / "e196_pass1_cache.pkl", "wb"))
    if repro:
        print(f"reproduction check of single-W percentiles vs the E194 cache (mean |difference| per family): median {np.median(repro):.4f}, max {np.max(repro):.4f}")

    print("pass 2: nested leave-one-family-out meta-models for the three W inputs", flush=True)

    def pboot(sa, sb, lab, idk, nb=2000):
        if len(idk) < 2:
            return float("nan"), float("nan")
        dd = (sa - sb)[idk]
        lb = lab[idk]
        cmn = np.array([dd[lb == c_].mean() for c_ in np.unique(lb)])
        bs_ = [cmn[rng.integers(0, len(cmn), len(cmn))].mean() for _ in range(nb)]
        return float(np.percentile(bs_, 2.5)), float(np.percentile(bs_, 97.5))

    rows = []
    for f_ in fams:
        S = store[f_]
        arm_pos, arm_pool = {}, {}
        for v_ in ("s", "b", "bu"):
            Xs, ys, ws = [], [], []
            for g_ in fams:
                if store[g_]["grp"] == S["grp"]:
                    continue
                Fp_, Fd_ = store[g_]["V"][v_]["Fp"], store[g_]["V"][v_]["Fd"]
                Xs += [Fp_, Fd_]
                ys += [np.ones(len(Fp_)), np.zeros(len(Fd_))]
                ws += [np.full(len(Fp_), 1.0 / len(Fp_)), np.full(len(Fd_), 1.0 / len(Fd_))]
            Xs, ys, ws = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
            sc_m = StandardScaler().fit(Xs)
            meta = LogisticRegression(C=1.0, max_iter=2000).fit(sc_m.transform(Xs), ys, sample_weight=ws)
            pwp = S["pw_pool"]["b" if v_ != "s" else "s"].astype(float)
            Fm = feat_mat(pwp, pg_pool, msh_mls, S["ml_pool"].astype(float), S["u_pool"][v_].astype(float))
            cm_pool = meta.decision_function(sc_m.transform(Fm))
            cm_pos = meta.decision_function(sc_m.transform(S["V"][v_]["Fp"]))
            srt_ = np.sort(cm_pool)
            arm_pool["C" + v_], arm_pos["C" + v_] = pct_of(srt_, cm_pool), pct_of(srt_, cm_pos)
        arm_pool["Ws"], arm_pos["Ws"] = S["pw_pool"]["s"].astype(float), S["V"]["s"]["pw_pos"]
        arm_pool["Wb"], arm_pos["Wb"] = S["pw_pool"]["b"].astype(float), S["V"]["b"]["pw_pos"]
        ids, own, idk, lab = S["ids"], S["own"], S["idk"], S["lab"]
        r = dict(family=f_, n=len(ids), matched=len(idk), B0_plain=S["b0p"], evaluable=S["evalble"])
        sh = {k_: shares_of(own, arm_pos[k_], arm_pool[k_]) for k_ in ("Ws", "Wb", "Cs", "Cb", "Cbu")}
        for k_ in sh:
            r[k_] = cw_mean(sh[k_], lab, idk) if len(idk) else float("nan")
        for nm_, (k1, k2) in {"d_Wb": ("Wb", "Ws"), "d_Cb": ("Cb", "Cs"), "d_Cbu": ("Cbu", "Cb"), "d_CbWb": ("Cb", "Wb"), "d_CsWs": ("Cs", "Ws")}.items():
            r[nm_] = r[k1] - r[k2]
            r["lo_" + nm_], r["hi_" + nm_] = pboot(sh[k1], sh[k2], lab, idk)
        rows.append(r)
        print(f"  {f_:30s} n={r['n']:3d} ev={str(r['evaluable']):5s} Ws {r['Ws']:.3f} Wb {r['Wb']:.3f} Cs {r['Cs']:.3f} Cb {r['Cb']:.3f} Cbu {r['Cbu']:.3f}", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(R / "e196_table.csv", index=False)

    E = T[T["evaluable"]]
    I = E[E["Wb"] < 0.90]
    print(f"\nevaluable families {len(E)}; informative (Wb < 0.90) {len(I)}: {', '.join(I['family'])}")
    for k_ in ("d_Wb", "d_Cb", "d_Cbu", "d_CbWb", "d_CsWs"):
        d = E[k_].to_numpy()
        print(f"  {k_:7s} mean {d.mean():+.3f}  median {np.median(d):+.3f}  gains {int((d > 0).sum())}/{len(d)}  worst {d.min():+.3f} ({E.loc[E[k_].idxmin(), 'family']})")
    g1 = E["d_Cb"].mean() >= -0.005
    g2 = E["d_Cb"].min() >= -0.03
    g3 = E["d_Wb"].mean() >= -0.005
    dI = I["d_CbWb"].to_numpy()
    if len(dI) >= 2:
        bsI = np.array([dI[rng.integers(0, len(dI), len(dI))].mean() for _ in range(a.n_boot)])
        loI = float(np.percentile(bsI, 2.5))
    else:
        loI = float("nan")
    g4 = bool(len(dI) >= 2 and dI.mean() >= 0.02 and loI > 0 and E["d_CbWb"].min() > -0.05)
    bag_ok = bool(g1 and g2 and g3)
    u_bag = bool(bag_ok and E["d_Cbu"].mean() >= -0.005 and E["d_Cbu"].min() >= -0.03)
    print(f"\nG1 mean(Cb-Cs) >= -0.005: {g1} ({E['d_Cb'].mean():+.3f});  G2 worst(Cb-Cs) >= -0.03: {g2} ({E['d_Cb'].min():+.3f});  G3 mean(Wb-Ws) >= -0.005: {g3} ({E['d_Wb'].mean():+.3f})")
    print(f"G4 (C at bag level, informative set): mean(Cb-Wb) {dI.mean() if len(dI) else float('nan'):+.3f}, 95% lower {loI:+.3f}, worst all-evaluable {E['d_CbWb'].min():+.3f} -> {g4}")
    reading = ("BAGGED W UNDER C ACCEPTED: production C on bagged-W features" if bag_ok else "BAGGED W NOT ACCEPTED UNDER C: production C on single-W features") + ("; u from the bag members" if u_bag else "; u from 5 subsample members") + ("; C supported at bag level (G4)" if g4 else "; C NOT clearly supported at bag level (G4 failed)")
    print("READING (as declared): " + reading)
    import json as _j
    (R / "e196_result.json").write_text(_j.dumps(dict(w_input="bag" if bag_ok else "single", u_source="bag" if u_bag else "sub5", g1=bool(g1), g2=bool(g2), g3=bool(g3), g4=g4, reading=reading), indent=1))
    print("\nwrote reports\\e196_table.csv, e196_pass1_cache.pkl, e196_result.json")


if __name__ == "__main__":
    main()
