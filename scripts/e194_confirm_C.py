#!/usr/bin/env python
"""E194 (declared in docs/experiment_log.md BEFORE it is run): frozen confirmation of the E193 arm C (learned W/GF blend) on families that were in neither the 22-family pool nor E193.
Frozen C: the E193 arm exactly (logistic regression C=1 on [logit W, logit GF, maxsim_HTS, maxsim_lit, u, logitW*maxsim_lit, logitGF*(maxsim_HTS-maxsim_lit)], positives vs 3,000 MLSMR decoys, every family weight 1), fitted ONCE on all 22 families' leave-one-company-out features (pass 1 is identical to E193 and is cached in reports\\e194_pass1_cache.pkl).
Confirmation set: the E185 series not in the pool (ARDP2022, CMDC2022, ML213, LIU2019, MUSELLA2022; reports\\e185_series_not_in_pool.csv, minus anything now in the 22-family pool) scored as ONE pooled family E185_ALL (primary) with the per-series values descriptive. W for it = the E188 recipe trained on the 22-family pool minus compounds >= 0.70 to the set (5 members for u).
Gate (primary, declared): W < 0.90 (else UNINFORMATIVE) and C - W >= +0.02 and the lower bound of the paired cluster bootstrap (Butina 0.60 clusters, 5,000 resamples, 95 %) > 0 -> C CONFIRMED; otherwise NOT CONFIRMED. A, B, AVG, GF are reported, not gated. The script refuses to rescore (reports\\e194_confirm_table.csv exists) without --force-rescore.
Usage: python scripts\\e194_confirm_C.py --workers 8   (pass 1 repeats E193's cost once, then it is cached; one job at a time)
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
    ap2_guard = (DIRS["reports"] / "e194_confirm_table.csv").exists() and not a.force_rescore
    if ap2_guard:
        raise SystemExit("reports\\e194_confirm_table.csv exists: the confirmation set was already scored once (--force-rescore needs a logged reason)")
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
    n_orig = len(pool)
    e185 = pd.read_csv(R / "e185_series_not_in_pool.csv", dtype=str, keep_default_na=False)
    pre_ = len(pool)
    add("E185_ALL", list(e185["smiles"]), "locked")
    ser_of = {}
    for sm_e, se_e in zip(e185["smiles"], e185["series"]):
        m_e = standardize(sm_e)
        if m_e is not None:
            ser_of[Chem.MolToSmiles(m_e)] = se_e
    series_new = np.array([ser_of.get(pool[i], "?") for i in range(pre_, len(pool))])
    print(f"E185 confirmation compounds: {len(series_new)} of {len(e185)} (the rest are already in the 22-family pool); per series: {dict(pd.Series(series_new).value_counts())}")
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

    def fold_features(ids, tr):
        """W (+5 members), GF, similarity signals for the compounds ids with training set tr; returns pool-side and positive-side arrays"""
        pred = train_one(tr)
        s_pool = pred(Xmls)
        srt = np.sort(s_pool)
        pw_pool = pct_of(srt, s_pool)
        pw_pos = pct_of(srt, pred(Xlit[ids]))
        mem_pool, mem_pos = [], []
        for _ in range(a.members):
            sub = rng.choice(tr, int(0.8 * len(tr)), replace=False)
            pm = train_one(sub)
            sp_ = pm(Xmls)
            sr_ = np.sort(sp_)
            mem_pool.append(pct_of(sr_, sp_))
            mem_pos.append(pct_of(sr_, pm(Xlit[ids])))
        u_pool, u_pos = np.std(mem_pool, axis=0), np.std(mem_pos, axis=0)
        su = np.sort(u_pool)
        ru_pool, ru_pos = pct_of(su, u_pool), pct_of(su, u_pos)
        tfp = [pfp[j] for j in tr]
        ml_pool = np.array([max(DataStructs.BulkTanimotoSimilarity(fp_, tfp)) for fp_ in mls_fp])
        ml_pos = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], tfp)) for i in ids])
        g_raw = np.asarray(gf([pool[i] for i in ids]), float)
        pg_pos = np.where(np.isfinite(g_raw), pctg(g_raw), 0.5)
        return dict(pw_pool=pw_pool, pw_pos=pw_pos, pg_pos=pg_pos, mh_pos=msh_pool[ids], ml_pool=ml_pool, ml_pos=ml_pos, u_pool=u_pool, u_pos=u_pos, ru_pool=ru_pool, ru_pos=ru_pos)

    cache = R / "e194_pass1_cache.pkl"
    fams = sorted(set(famv[:n_orig]))
    if cache.exists() and not a.refresh:
        store = pickle.load(open(cache, "rb"))
        print(f"pass 1 loaded from {cache.name}: {len(store)} families", flush=True)
    else:
        store = {}
        print(f"pass 1 (identical to E193): {len(fams)} families, {a.members} W members each", flush=True)
        for f_ in fams:
            ids = np.where(famv[:n_orig] == f_)[0]
            sims = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in ids])) for i in range(n_orig)])
            tr = np.array([i for i in range(n_orig) if grp[i] != groupof(f_) and sims[i] < 0.70])
            ff = fold_features(ids, tr)
            Fp = feat_mat(ff["pw_pos"], ff["pg_pos"], ff["mh_pos"], ff["ml_pos"], ff["u_pos"])
            dsel = rng.choice(len(mls), n_dec, replace=False)
            Fm = feat_mat(ff["pw_pool"], pg_pool, msh_mls, ff["ml_pool"], ff["u_pool"])[dsel]
            store[f_] = dict(Fp=Fp, Fd=Fm, grp=groupof(f_), pw_pos=ff["pw_pos"])
            print(f"  pass 1 done: {f_:30s} n={len(ids):3d}", flush=True)
        pickle.dump(store, open(cache, "wb"))
    old_f = R / "e193_router_features.csv"
    if old_f.exists():
        o_ = pd.read_csv(old_f)
        dif = []
        for f_ in fams:
            a1 = o_.loc[o_["family"] == f_, "pctW"].to_numpy()
            if f_ in store and len(a1) == len(store[f_]["pw_pos"]):
                dif.append(float(np.abs(a1 - store[f_]["pw_pos"]).mean()))
        if dif:
            print(f"reproduction check vs E193 (mean |pctW difference| per family): median {np.median(dif):.4f}, max {np.max(dif):.4f}")

    # ---- frozen meta-model C: all 22 families ----
    Xs, ys, ws = [], [], []
    for f_ in fams:
        S = store[f_]
        Xs += [S["Fp"], S["Fd"]]
        ys += [np.ones(len(S["Fp"])), np.zeros(len(S["Fd"]))]
        ws += [np.full(len(S["Fp"]), 1.0 / len(S["Fp"])), np.full(len(S["Fd"]), 1.0 / len(S["Fd"]))]
    Xs, ys, ws = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    sc_m = StandardScaler().fit(Xs)
    meta = LogisticRegression(C=1.0, max_iter=2000).fit(sc_m.transform(Xs), ys, sample_weight=ws)
    names_ = ["logitW", "logitGF", "maxsim_HTS", "maxsim_lit", "u", "logitW*maxsim_lit", "logitGF*(HTS-lit)"]
    print("frozen C coefficients (standardized features): " + ", ".join(f"{k}={v:+.3f}" for k, v in zip(names_, meta.coef_[0])), flush=True)

    # ---- confirmation set ----
    ids = np.arange(n_orig, n)
    sims = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in ids])) for i in range(n_orig)])
    tr = np.array([i for i in range(n_orig) if sims[i] < 0.70])
    print(f"confirmation set E185_ALL: {len(ids)} compounds; training = {len(tr)} of {n_orig} pool positives ({n_orig - len(tr)} removed at >= 0.70 to the set)", flush=True)
    ff = fold_features(ids, tr)
    arm_pool = arms_from(ff["pw_pool"], pg_pool, msh_mls, ff["ml_pool"], ff["ru_pool"])
    arm_pos = arms_from(ff["pw_pos"], ff["pg_pos"], ff["mh_pos"], ff["ml_pos"], ff["ru_pos"])
    Fm_all = feat_mat(ff["pw_pool"], pg_pool, msh_mls, ff["ml_pool"], ff["u_pool"])
    Fp_new = feat_mat(ff["pw_pos"], ff["pg_pos"], ff["mh_pos"], ff["ml_pos"], ff["u_pos"])
    cm_pool = meta.decision_function(sc_m.transform(Fm_all))
    cm_pos = meta.decision_function(sc_m.transform(Fp_new))
    csrt = np.sort(cm_pool)
    arm_pool["C"], arm_pos["C"] = pct_of(csrt, cm_pool), pct_of(csrt, cm_pos)
    own = decoys(ids)
    idk = np.array([j for j in range(len(ids)) if own[j] is not None])
    b0p = float(np.nanmean(shares_of(own, b0s([pool[i] for i in ids]), mls_b)[idk])) if len(idk) else float("nan")
    evalble = len(idk) >= 0.7 * len(ids) and len(idk) > 0 and 0.42 <= b0p <= 0.58
    lab = np.asarray(butina([pool[i] for i in ids], 0.60)[0])
    sh = {k_: shares_of(own, arm_pos[k_], arm_pool[k_]) for k_ in ("W", "GF", "AVG", "A", "B", "C", "BAND")}
    band_pos = bandf(np.maximum(ff["mh_pos"], ff["ml_pos"]))
    rows = []
    r = dict(set="E185_ALL", n=len(ids), matched=len(idk), B0_plain=b0p, evaluable=evalble, frac_IN=float((band_pos == "IN").mean()), frac_BORDER=float((band_pos == "BORDER").mean()), frac_OUT=float((band_pos == "OUT").mean()))
    for k_ in sh:
        r[k_] = cw_mean(sh[k_], lab, idk) if len(idk) else float("nan")
    for k_ in ("AVG", "A", "B", "C", "BAND"):
        r["d_" + k_] = r[k_] - r["W"]
        r["lo_" + k_] = r["hi_" + k_] = float("nan")
        if len(idk) > 1:
            dd = (sh[k_] - sh["W"])[idk]
            lb = lab[idk]
            cmn = np.array([dd[lb == c_].mean() for c_ in np.unique(lb)])
            bs_ = [cmn[rng.integers(0, len(cmn), len(cmn))].mean() for _ in range(a.n_boot)]
            r["lo_" + k_], r["hi_" + k_] = float(np.percentile(bs_, 2.5)), float(np.percentile(bs_, 97.5))
    rows.append(r)
    for se in sorted(set(series_new)):
        sub = np.where(series_new == se)[0]
        if len(sub) < 2:
            continue
        lab_s = np.asarray(butina([pool[ids[j]] for j in sub], 0.60)[0])
        idk_s = np.array([t for t, j in enumerate(sub) if own[j] is not None])
        rs = dict(set="series_" + se, n=len(sub), matched=len(idk_s), frac_IN=float((band_pos[sub] == "IN").mean()), frac_BORDER=float((band_pos[sub] == "BORDER").mean()), frac_OUT=float((band_pos[sub] == "OUT").mean()))
        for k_ in sh:
            rs[k_] = cw_mean(sh[k_][sub], lab_s, idk_s) if len(idk_s) else float("nan")
        for k_ in ("AVG", "A", "B", "C", "BAND"):
            rs["d_" + k_] = rs[k_] - rs["W"]
        rows.append(rs)
    T = pd.DataFrame(rows)
    T.to_csv(R / "e194_confirm_table.csv", index=False)
    pd.DataFrame(dict(smiles=[pool[i] for i in ids], series=series_new, pctW=ff["pw_pos"], pctGF=ff["pg_pos"], pctC=arm_pos["C"], maxsim_HTS=ff["mh_pos"], maxsim_lit=ff["ml_pos"], u_W=ff["u_pos"])).to_csv(R / "e194_confirm_compounds.csv", index=False)
    print("\n" + T[["set", "n", "matched", "frac_IN", "frac_OUT", "W", "GF", "AVG", "A", "B", "C", "BAND"]].round(3).to_string(index=False))
    p = T.iloc[0]
    print(f"\nPRIMARY E185_ALL: n={int(p['n'])} matched={int(p['matched'])} B0_plain={p['B0_plain']:.3f} evaluable={p['evaluable']}  W {p['W']:.3f}  C {p['C']:.3f}  C-W {p['d_C']:+.3f} [{p['lo_C']:+.3f}, {p['hi_C']:+.3f}]")
    for k_ in ("A", "B", "AVG", "BAND"):
        print(f"   (descriptive) {k_}-W {p['d_' + k_]:+.3f} [{p['lo_' + k_]:+.3f}, {p['hi_' + k_]:+.3f}]")
    if not p["evaluable"]:
        print("READING (as declared): NOT EVALUABLE (B0 plain check or matching failed): no reading")
    elif p["W"] >= 0.90:
        print("READING (as declared): UNINFORMATIVE (W at ceiling >= 0.90)")
    else:
        ok = p["d_C"] >= 0.02 and p["lo_C"] > 0
        print(f"READING (as declared): C {'CONFIRMED' if ok else 'NOT CONFIRMED'}")
    for _, rs in T.iloc[1:].iterrows():
        if rs["n"] >= 10 and rs["d_C"] < -0.05:
            print(f"  WARNING: C loses more than 0.05 on {rs['set']} ({rs['d_C']:+.3f})")
    print("\nwrote reports\\e194_confirm_table.csv, e194_confirm_compounds.csv")


if __name__ == "__main__":
    main()
