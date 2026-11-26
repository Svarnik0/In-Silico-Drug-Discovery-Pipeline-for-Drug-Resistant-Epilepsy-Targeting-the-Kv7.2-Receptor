#!/usr/bin/env python
"""E195 (declared in docs/experiment_log.md BEFORE it is run): two tests of the E193 arm C where W is weak.
Part 1, WEAK-FAMILY STRESS TEST (development, descriptive; the weak set is chosen from E193 results): the weak families are those with W < 0.80 in E193: Knopp, Ostacolo, chembl_g0, chembl_g6, LOCKED_Biohaven2023b. A meta-model C15 is fitted on the cached E194 pass-1 features of ALL OTHER families excluding every weak family and the whole Biohaven company group (so it never sees weak-family behaviour), then scores the five weak families (fold features recomputed: same training sets as E193). Reading: C15 holds if it beats W on >= 4 of 5, mean C15 - W >= +0.05, and no family loses > 0.05. E193's nested C (which could learn from the other weak families) is printed beside it for comparison.
Part 2, CONFIRMATION on Simcere WO2014048165 (unseen family; reports\\e195_simcere_wo2014048165_rows.csv, label A rows not in the pool): frozen C = E194 meta (all 22 families), W trained on the 22-family pool minus compounds >= 0.70 to the set. Gate: evaluable; W < 0.90 else UNINFORMATIVE; C - W >= +0.02 with the paired cluster bootstrap 95 % lower bound > 0 -> C CONFIRMED, else NOT CONFIRMED. C15, A, B, AVG, GF, BAND descriptive.
Needs reports\\e194_pass1_cache.pkl from E194. Refuses to rescore if reports\\e195_part2_table.csv exists (--force-rescore needs a logged reason).
Usage: python scripts\\e195_weak_and_simcere.py --workers 8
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
    ap2_guard = (DIRS["reports"] / "e195_part2_table.csv").exists() and not a.force_rescore
    if ap2_guard:
        raise SystemExit("reports\\e195_part2_table.csv exists: the Simcere set was already scored once (--force-rescore needs a logged reason)")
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
    sim_ = pd.read_csv(R / "e195_simcere_wo2014048165_rows.csv", dtype=str, keep_default_na=False)
    pre_ = len(pool)
    add("SIMCERE_ALL", list(sim_.loc[sim_["label"] == "A", "smiles"]), "locked")
    series_new = np.array(["SIMCERE"] * (len(pool) - pre_))
    print(f"Simcere confirmation compounds: {len(series_new)} of {int((sim_['label'] == 'A').sum())} label-A rows (the rest are already in the 22-family pool)")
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

    if not cache.exists():
        raise SystemExit("reports\\e194_pass1_cache.pkl missing: run E194 first")
    WEAK = ["Knopp", "paper_OSTACOLO2020_JMC63_163", "chembl_g0", "chembl_g6", "LOCKED_Biohaven2023b"]
    EXCL15 = set(WEAK) | {"LOCKED_Biohaven2023", "Biohaven"}

    def fit_meta(use):
        Xs, ys, ws = [], [], []
        for f_ in use:
            S = store[f_]
            Xs += [S["Fp"], S["Fd"]]
            ys += [np.ones(len(S["Fp"])), np.zeros(len(S["Fd"]))]
            ws += [np.full(len(S["Fp"]), 1.0 / len(S["Fp"])), np.full(len(S["Fd"]), 1.0 / len(S["Fd"]))]
        Xs, ys, ws = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
        sc_ = StandardScaler().fit(Xs)
        return sc_, LogisticRegression(C=1.0, max_iter=2000).fit(sc_.transform(Xs), ys, sample_weight=ws)

    meta_sets = {"C": fams, "C15": [f_ for f_ in fams if f_ not in EXCL15]}
    metas = {k_: fit_meta(v_) for k_, v_ in meta_sets.items()}
    print(f"C15 trained on {len(meta_sets['C15'])} families: {', '.join(meta_sets['C15'])}", flush=True)

    def score_set(ids, tr, rng_):
        ff = fold_features(ids, tr)
        arm_pool = arms_from(ff["pw_pool"], pg_pool, msh_mls, ff["ml_pool"], ff["ru_pool"])
        arm_pos = arms_from(ff["pw_pos"], ff["pg_pos"], ff["mh_pos"], ff["ml_pos"], ff["ru_pos"])
        Fm_all = feat_mat(ff["pw_pool"], pg_pool, msh_mls, ff["ml_pool"], ff["u_pool"])
        Fp_new = feat_mat(ff["pw_pos"], ff["pg_pos"], ff["mh_pos"], ff["ml_pos"], ff["u_pos"])
        for k_, (sc_, mt_) in metas.items():
            cp, cq = mt_.decision_function(sc_.transform(Fm_all)), mt_.decision_function(sc_.transform(Fp_new))
            srt_ = np.sort(cp)
            arm_pool[k_], arm_pos[k_] = pct_of(srt_, cp), pct_of(srt_, cq)
        own = decoys(ids)
        idk = np.array([j for j in range(len(ids)) if own[j] is not None])
        b0p = float(np.nanmean(shares_of(own, b0s([pool[i] for i in ids]), mls_b)[idk])) if len(idk) else float("nan")
        ev = len(idk) >= 0.7 * len(ids) and len(idk) > 0 and 0.42 <= b0p <= 0.58
        lab = np.asarray(butina([pool[i] for i in ids], 0.60)[0]) if len(ids) > 1 else np.zeros(1, int)
        sh = {k_: shares_of(own, arm_pos[k_], arm_pool[k_]) for k_ in ("W", "GF", "AVG", "A", "B", "C", "C15", "BAND")}
        bp = bandf(np.maximum(ff["mh_pos"], ff["ml_pos"]))
        r = dict(n=len(ids), matched=len(idk), B0_plain=b0p, evaluable=ev, frac_IN=float((bp == "IN").mean()), frac_OUT=float((bp == "OUT").mean()))
        for k_ in sh:
            r[k_] = cw_mean(sh[k_], lab, idk) if len(idk) else float("nan")
        for k_ in ("AVG", "A", "B", "C", "C15", "BAND"):
            r["d_" + k_] = r[k_] - r["W"]
            r["lo_" + k_] = r["hi_" + k_] = float("nan")
            if len(idk) > 1:
                dd = (sh[k_] - sh["W"])[idk]
                lb = lab[idk]
                cmn = np.array([dd[lb == c_].mean() for c_ in np.unique(lb)])
                bs_ = [cmn[rng_.integers(0, len(cmn), len(cmn))].mean() for _ in range(a.n_boot)]
                r["lo_" + k_], r["hi_" + k_] = float(np.percentile(bs_, 2.5)), float(np.percentile(bs_, 97.5))
        return r, ff, arm_pos

    # ---------------- Part 1: weak-family stress test ----------------
    print("\nPART 1: weak families (W < 0.80 in E193) with the meta-model that never saw them", flush=True)
    e193 = pd.read_csv(R / "e193_router_dev_table.csv").set_index("family") if (R / "e193_router_dev_table.csv").exists() else None
    rows1 = []
    for f_ in WEAK:
        ids = np.where(famv[:n_orig] == f_)[0]
        sims = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in ids])) for i in range(n_orig)])
        tr = np.array([i for i in range(n_orig) if grp[i] != groupof(f_) and sims[i] < 0.70])
        r, _, _ = score_set(ids, tr, np.random.default_rng(SEED + 17))
        r["family"] = f_
        r["C_E193_nested"] = float(e193.loc[f_, "C"]) if e193 is not None and f_ in e193.index else float("nan")
        r["W_E193"] = float(e193.loc[f_, "W"]) if e193 is not None and f_ in e193.index else float("nan")
        rows1.append(r)
        print(f"  {f_:30s} n={r['n']:3d} OUT {r['frac_OUT']:.2f}  W {r['W']:.3f} (E193 {r['W_E193']:.3f})  GF {r['GF']:.3f}  C15 {r['C15']:.3f} ({r['d_C15']:+.3f} [{r['lo_C15']:+.3f}, {r['hi_C15']:+.3f}])  C(all-22 meta, leaky) {r['C']:.3f}  C E193-nested {r['C_E193_nested']:.3f}  A {r['A']:.3f} B {r['B']:.3f}", flush=True)
    T1 = pd.DataFrame(rows1)
    T1.to_csv(R / "e195_part1_weak_table.csv", index=False)
    d15 = T1["d_C15"].to_numpy()
    ok1 = int((d15 > 0).sum()) >= 4 and d15.mean() >= 0.05 and d15.min() > -0.05
    print(f"\nPART 1 READING (descriptive): C15 - W mean {d15.mean():+.3f}, gains {int((d15 > 0).sum())}/5, worst {d15.min():+.3f} ({T1.loc[T1['d_C15'].idxmin(), 'family']}) -> {'HOLDS' if ok1 else 'DOES NOT HOLD'}")
    print("  note: the column 'C (all-22 meta, leaky)' contains these families in its training and is shown only to see how much the exclusion costs")

    # ---------------- Part 2: Simcere confirmation ----------------
    print("\nPART 2: Simcere WO2014048165 (unseen)", flush=True)
    ids = np.arange(n_orig, n)
    if len(ids) < 8:
        raise SystemExit(f"Simcere set has only {len(ids)} compounds not in the pool: no confirmation possible")
    sims = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in ids])) for i in range(n_orig)])
    tr = np.array([i for i in range(n_orig) if sims[i] < 0.70])
    print(f"Simcere set: {len(ids)} compounds; training = {len(tr)} of {n_orig} pool positives ({n_orig - len(tr)} removed at >= 0.70 to the set)", flush=True)
    r2, ff2, arm_pos2 = score_set(ids, tr, np.random.default_rng(SEED + 29))
    T2 = pd.DataFrame([dict(set="SIMCERE_ALL", **r2)])
    T2.to_csv(R / "e195_part2_table.csv", index=False)
    pd.DataFrame(dict(smiles=[pool[i] for i in ids], pctW=ff2["pw_pos"], pctGF=ff2["pg_pos"], pctC=arm_pos2["C"], pctC15=arm_pos2["C15"], maxsim_HTS=ff2["mh_pos"], maxsim_lit=ff2["ml_pos"])).to_csv(R / "e195_simcere_compounds.csv", index=False)
    print(f"  n={r2['n']} matched={r2['matched']} B0_plain={r2['B0_plain']:.3f} evaluable={r2['evaluable']}  IN/OUT {r2['frac_IN']:.2f}/{r2['frac_OUT']:.2f}")
    print(f"  W {r2['W']:.3f}  GF {r2['GF']:.3f}  AVG {r2['AVG']:.3f}  A {r2['A']:.3f}  B {r2['B']:.3f}  C {r2['C']:.3f}  C15 {r2['C15']:.3f}  BAND {r2['BAND']:.3f}")
    print(f"  C - W {r2['d_C']:+.3f} [{r2['lo_C']:+.3f}, {r2['hi_C']:+.3f}]   (descriptive) C15 - W {r2['d_C15']:+.3f} [{r2['lo_C15']:+.3f}, {r2['hi_C15']:+.3f}]  A - W {r2['d_A']:+.3f}  B - W {r2['d_B']:+.3f}  AVG - W {r2['d_AVG']:+.3f}  BAND - W {r2['d_BAND']:+.3f}")
    if not r2["evaluable"]:
        print("PART 2 READING (as declared): NOT EVALUABLE (B0 plain check or matching failed): no reading")
    elif r2["W"] >= 0.90:
        print("PART 2 READING (as declared): UNINFORMATIVE (W at ceiling >= 0.90)")
    else:
        ok = r2["d_C"] >= 0.02 and r2["lo_C"] > 0
        print(f"PART 2 READING (as declared): C {'CONFIRMED' if ok else 'NOT CONFIRMED'}")
    print("\nwrote reports\\e195_part1_weak_table.csv, e195_part2_table.csv, e195_simcere_compounds.csv")


if __name__ == "__main__":
    main()
