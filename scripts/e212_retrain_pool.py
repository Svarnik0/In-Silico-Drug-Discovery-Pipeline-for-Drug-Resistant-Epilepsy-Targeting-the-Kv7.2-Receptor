#!/usr/bin/env python
"""
E212 (declared in docs/experiment_log.md BEFORE it is run): RETRAIN of the production W and C on the E197 pool PLUS all newly burned or used sets, as a patched copy of scripts\\e197_production_wc.py (same recipe, same fixed rules, nothing tuned; Steps 1-4 as in the E197 declaration).
Pool additions (label A only, flat-structure dedup against everything already in the pool, added AFTER E185_ALL so the cached families keep their indices): Biohaven2023c = E201 (WO2023164536) + E202 (WO2023164538); Lundbeck = E199 (scored in E205); Ono = E207 (scored in E210). Not added: E200 (already in the pool, E206), E203 (3 compounds), E208 (its actives are already in the pool, E209; one new A), the G and I labels of E201/E202 (A only, as for Knopp).
Explicit negatives: the 35 E208 inactives (+/-) not in the pool (E209/E211) are split deterministically by sorting the InChIKey first block: every third (positions 0, 3, 6, ...) = 12 HELD OUT, the other 23 are added to the W training block as label-0 rows with the literature indicator column = 1 (weight 1, not replicated; the matched MEDCHEM negatives are unchanged). They are not used by C. E208 I compounds flat-identical to pool positives are skipped (conflicting labels).
Held-out check (descriptive, declared): after the fit the 12 held-out inactives are scored with the new production scorers; E211 had W and C at share >= 0.90 of 1.00. Reading: within-family learning = share (W bag) >= 0.90 is <= 0.50; otherwise NOT LEARNED. The 23 trained inactives (in-sample) are printed for comparison.
Pass 1 (leave-one-family-out) is computed for the four families without a cache entry (E185_ALL and the three new ones); the other families reuse the E196 cache (their out-of-family W did not see the new families: disclosed, as E197 did for E185_ALL).
Outputs (v1 is NOT overwritten): models\\c_production_v2.joblib, models\\w_production_v3.joblib, reports\\phase3_table_newC2.csv, reports\\e212_production_info.json, reports\\e212_heldout_negatives.csv. Refuses to overwrite c_production_v2.joblib without --force-rescore.
No performance claim is made; C stays NOT CONFIRMED. After this run no locked family remains: any further proof needs a NEW unseen family or the prospective CRO test.
Usage: python scripts\\e212_retrain_pool.py --workers 8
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
    if (R_ := DIRS["reports"]).exists() and (R_.parent / "models" / "c_production_v2.joblib").exists() and not a.force_rescore:
        raise SystemExit("models\\c_production_v2.joblib exists: retrained C already fitted (--force-rescore needs a logged reason)")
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

    MED_MASK = {"m": np.ones(len(med), bool)}

    def feats(smiles):
        cc, dd = compute_features(list(smiles), a.workers)
        return matrix(cc, dd, keep)

    Xlit = feats(lit)

    def block(idx, kind, seed=0):
        ext = [lit[i] for i in idx]
        zp, bp = sc_all.transform(props(ext)), b0s(ext)
        avail = MED_MASK["m"].copy()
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
    e185 = pd.read_csv(R / "e185_series_not_in_pool.csv", dtype=str, keep_default_na=False)
    add("E185_ALL", list(e185["smiles"]), "patent")
    # E212: newly burned / used sets (label A only), added after E185_ALL
    def lab_a(*fns):
        out_ = []
        for fn_ in fns:
            d_ = pd.read_csv(next(p_ / fn_ for p_ in (R, P, R.parent / "data", R.parent) if (p_ / fn_).exists()), dtype=str, keep_default_na=False)
            out_ += list(d_.loc[d_["label"] == "A", "smiles"])
        return out_
    add("Biohaven2023c", lab_a("e201_biohaven_wo2023164536_rows.csv", "e202_biohaven_wo2023164538_rows.csv"), "patent")
    add("Lundbeck", lab_a("e199_lundbeck_us10590067_rows.csv"), "patent")
    add("Ono", lab_a("e207_ono_us10196358_rows.csv"), "patent")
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
    # E212 explicit negatives: E208 inactives not in the pool; deterministic split by sorted InChIKey block, every third held out
    e208_ = pd.read_csv(next(p_ / "e208_biohaven_us12351559_rows.csv" for p_ in (R, P, R.parent / "data", R.parent) if (p_ / "e208_biohaven_us12351559_rows.csv").exists()), dtype=str, keep_default_na=False)
    pik_ = {MolToInchiKey(Chem.MolFromSmiles(s_))[:14] for s_ in pool}
    neg_, seen_n = [], set()
    for lb_, s_ in zip(e208_["label"], e208_["smiles"]):
        m_ = standardize(s_)
        if lb_ != "I" or m_ is None:
            continue
        k_ = MolToInchiKey(m_)[:14]
        if k_ in pik_ or k_ in seen_n:
            continue
        seen_n.add(k_)
        neg_.append((k_, Chem.MolToSmiles(m_)))
    neg_.sort()
    neg_held = [s_ for i_, (k_, s_) in enumerate(neg_) if i_ % 3 == 0]
    neg_train = [s_ for i_, (k_, s_) in enumerate(neg_) if i_ % 3 != 0]
    print(f"E208 inactives not in the pool: {len(neg_)}; trained {len(neg_train)}, held out {len(neg_held)}", flush=True)
    NEG_X = feats(neg_train)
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
    groupof = lambda f_: "BIOHAVEN" if f_ in ("Biohaven", "LOCKED_Biohaven2023", "LOCKED_Biohaven2023b", "Biohaven2023c") else f_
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
        Xb, yb = vstack(Xb, NEG_X), np.r_[yb, np.zeros(NEG_X.shape[0], int)]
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

    import joblib
    res = json.loads((R / "e196_result.json").read_text())
    use_bag = res["w_input"] == "bag"
    vkey = "s" if not use_bag else ("bu" if res["u_source"] == "bag" else "b")
    u_bag = use_bag and res["u_source"] == "bag"
    print(f"E196 reading: {res['reading']} -> W input {'bagged' if use_bag else 'single'}, u from {'bag members' if u_bag else '5 subsample members'}, feature variant {vkey}", flush=True)
    cache = pickle.load(open(R / "e196_pass1_cache.pkl", "rb"))
    fams = sorted(set(famv[:n_orig]))
    fc2 = pd.Series(famv[:n_orig]).value_counts()
    for f_new in ("Biohaven2023c", "Lundbeck", "Ono"):
        if fc2.get(f_new, 0) < a.min_pos:
            raise SystemExit(f"{f_new} has only {fc2.get(f_new, 0)} compounds (< {a.min_pos}): it would be pooled into SMALL_POOLED and change the cached family; stop and report")
    if fc2.get("E185_ALL", 0) < a.min_pos:
        raise SystemExit(f"E185_ALL has only {fc2.get('E185_ALL', 0)} compounds (< {a.min_pos}): it would be pooled into SMALL_POOLED and change the cached family; stop and report")
    store = {}
    for f_ in fams:
        ids = np.where(famv[:n_orig] == f_)[0]
        if f_ in cache:
            if cache[f_]["n"] != len(ids):
                raise SystemExit(f"family {f_}: cache n {cache[f_]['n']} != current {len(ids)}; the pool changed since E196. Stop and report")
            store[f_] = cache[f_]["V"][vkey]
            continue
        print(f"  pass 1 for the new family {f_} (n={len(ids)})", flush=True)
        ff = fold_features(ids, lofo_prep(f_, ids))
        dsel = rng.choice(len(mls), n_dec, replace=False)
        store[f_] = variants(ff, dsel)[vkey]
    print(f"families in the meta-model: {len(store)}: {', '.join(sorted(store))}", flush=True)

    # ---- meta-model C on all families ----
    Xs, ys, ws = [], [], []
    for f_ in fams:
        Fp_, Fd_ = store[f_]["Fp"], store[f_]["Fd"]
        Xs += [Fp_, Fd_]
        ys += [np.ones(len(Fp_)), np.zeros(len(Fd_))]
        ws += [np.full(len(Fp_), 1.0 / len(Fp_)), np.full(len(Fd_), 1.0 / len(Fd_))]
    Xs, ys, ws = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    sc_m = StandardScaler().fit(Xs)
    meta = LogisticRegression(C=1.0, max_iter=2000).fit(sc_m.transform(Xs), ys, sample_weight=ws)
    names_ = ["logitW", "logitGF", "maxsim_HTS", "maxsim_lit", "u", "logitW*maxsim_lit", "logitGF*(HTS-lit)"]
    print("production C coefficients (standardised features): " + ", ".join(f"{k}={v:+.3f}" for k, v in zip(names_, meta.coef_[0])), flush=True)
    print("(E194 frozen C coefficients are in the log; a sign flip of a large coefficient is a warning, not a gate)")

    # ---- production W on dev + the whole pool ----
    print("fitting the production W on dev HTS + the whole pool ...", flush=True)
    guard_fp = pfp
    ok = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s_)), guard_fp)) < 0.50 for s_ in med])
    print(f"MEDCHEM negatives kept after excluding >= 0.50 to any pool positive: {int(ok.sum())} of {len(med)}", flush=True)
    MED_MASK["m"] = ok
    all_idx = np.arange(n_orig)
    prod = fit_models(all_idx, use_bag)
    prodB = prod if use_bag else fit_models(all_idx, True)
    wB_srt = np.sort(member_logits(prodB, Xmls).mean(axis=0))
    L_mls = member_logits(prod, Xmls)
    wm = L_mls.mean(axis=0)
    w_srt = np.sort(wm)
    pw_mls = pct_of(w_srt, wm)
    subs = []
    if u_bag:
        mem_srts = [np.sort(L_mls[i_]) for i_ in range(L_mls.shape[0])]
        u_mls = np.std([pct_of(mem_srts[i_], L_mls[i_]) for i_ in range(L_mls.shape[0])], axis=0)
    else:
        mem_srts = []
        for _ in range(a.members):
            sub = rng.choice(all_idx, int(0.8 * n_orig), replace=False)
            subs.append(fit_models(sub, False)[0])
        Ls = member_logits(subs, Xmls)
        mem_srts = [np.sort(Ls[i_]) for i_ in range(Ls.shape[0])]
        u_mls = np.std([pct_of(mem_srts[i_], Ls[i_]) for i_ in range(Ls.shape[0])], axis=0)
    print("max similarity of the MLSMR set to the full pool ...", flush=True)
    ml_mls = np.array([max(DataStructs.BulkTanimotoSimilarity(fp_, pfp)) for fp_ in mls_fp])
    F_mls = feat_mat(pw_mls, pg_pool, msh_mls, ml_mls, u_mls)
    cm_mls = meta.decision_function(sc_m.transform(F_mls))
    c_srt = np.sort(cm_mls)

    def prod_feat(smiles):
        Xn = feats(smiles)
        Ln = member_logits(prod, Xn)
        lw = Ln.mean(axis=0)
        pw = pct_of(w_srt, lw)
        lwB = member_logits(prodB, Xn).mean(axis=0)
        pwB = pct_of(wB_srt, lwB)
        if u_bag:
            u = np.std([pct_of(mem_srts[i_], Ln[i_]) for i_ in range(Ln.shape[0])], axis=0)
        else:
            Lsn = member_logits(subs, Xn)
            u = np.std([pct_of(mem_srts[i_], Lsn[i_]) for i_ in range(Lsn.shape[0])], axis=0)
        g_raw = np.asarray(gf(list(smiles)), float)
        pg = np.where(np.isfinite(g_raw), pctg(g_raw), 0.5)
        fps = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in smiles]
        mh = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, dpos)) for f_ in fps])
        ml = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, pfp)) for f_ in fps])
        F = feat_mat(pw, pg, mh, ml, u)
        cm = meta.decision_function(sc_m.transform(F))
        return dict(logitW=lwB, pctW=pwB, logitW_single=lw, pctW_single=pw, pctGF=pg, maxsim_HTS=mh, maxsim_lit=ml, u_W=u, pctC=pct_of(c_srt, cm), C_raw=cm)

    (R.parent / "models").mkdir(exist_ok=True)
    joblib.dump(dict(prod=prod, prodB=prodB, wB_srt=wB_srt, subs=subs, use_bag=use_bag, u_bag=u_bag, vkey=vkey, e196=res, w_srt=w_srt, mem_srts=mem_srts, c_srt=c_srt, meta=meta, sc_m=sc_m, names=names_,
                     pool=pool, famv=list(famv[:n_orig]), dpos_smiles=list(dev.loc[y == 1, "smiles_std"]), g_sorted=g_sorted), R.parent / "models" / "c_production_v2.joblib")
    joblib.dump(dict(prod=prodB, use_bag=True, w_srt=wB_srt, single_for_C=prod, single_srt=w_srt), R.parent / "models" / "w_production_v3.joblib")
    print("saved models\\c_production_v2.joblib and w_production_v3.joblib", flush=True)

    # ---- E212 held-out negatives (declared reading) ----
    hs = prod_feat(neg_held)
    ts = prod_feat(neg_train)
    share_w, share_c = float((hs["pctW"] >= 0.90).mean()), float((hs["pctC"] >= 0.90).mean())
    tr_w, tr_c = float((ts["pctW"] >= 0.90).mean()), float((ts["pctC"] >= 0.90).mean())
    held_reading = "WITHIN-FAMILY LEARNING (held-out W share >= 0.90 is <= 0.50)" if share_w <= 0.50 else "NOT LEARNED (held-out W share >= 0.90 is > 0.50)"
    print(f"held-out inactives n={len(neg_held)}: W bag share >= 0.90 {share_w:.2f} (median pct {np.median(hs['pctW']):.3f}), C share >= 0.90 {share_c:.2f} (median {np.median(hs['pctC']):.3f}); E211 before the retrain: 1.00 / 1.00")
    print(f"trained inactives n={len(neg_train)} (in-sample): W share >= 0.90 {tr_w:.2f}, C {tr_c:.2f}")
    print("READING (as declared): " + held_reading, flush=True)
    pd.DataFrame(dict(smiles=neg_held + neg_train, split=["held_out"] * len(neg_held) + ["trained"] * len(neg_train),
                      pctW=np.r_[hs["pctW"], ts["pctW"]], pctC=np.r_[hs["pctC"], ts["pctC"]], pctGF=np.r_[hs["pctGF"], ts["pctGF"]])).to_csv(R / "e212_heldout_negatives.csv", index=False)

    # ---- rescore the vendor table ----
    tab_ = pd.read_csv(R / "phase3_table_new.csv")
    smi_ = []
    for s_ in tab_["smiles"]:
        m_ = standardize(s_)
        smi_.append(Chem.MolToSmiles(m_) if m_ is not None else None)
    okv = np.array([s_ is not None for s_ in smi_])
    out = tab_.copy()
    if (~okv).any():
        print(f"WARNING: {int((~okv).sum())} vendor SMILES could not be standardised and are left unscored")
    pf = prod_feat([s_ for s_ in smi_ if s_ is not None])
    for k_, v_ in pf.items():
        col_ = np.full(len(out), np.nan)
        col_[okv] = v_
        out[k_] = col_
    out["score_W2"] = 1 / (1 + np.exp(-out["logitW"]))
    out["rank_W"] = out["pctW"].rank(ascending=False, method="first")
    out["rank_C"] = out["pctC"].rank(ascending=False, method="first")
    out["rank_best"] = out[["rank_W", "rank_C"]].min(axis=1)
    out["top100_both"] = (out["rank_W"] <= 100) & (out["rank_C"] <= 100)
    out = out.sort_values("rank_best").reset_index(drop=True)
    out.to_csv(R / "phase3_table_newC2.csv", index=False)
    from scipy.stats import spearmanr
    ow = R / "phase3_table_newC.csv"
    if ow.exists():
        prev = pd.read_csv(ow)[["cid", "logitW"]].rename(columns={"logitW": "prev_prodW"})
        mg = out.merge(prev, on="cid", how="inner")
        rho = spearmanr(mg["prev_prodW"], mg["logitW"], nan_policy="omit")[0]
        pr = set(mg.nlargest(50, "prev_prodW")["cid"])
        print(f"previous production W vs the new W on the vendor table: Spearman {rho:.3f}; top-50 overlap {len(pr & set(mg.nlargest(50, 'logitW')['cid']))}; top-100 overlap {len(set(mg.nlargest(100, 'prev_prodW')['cid']) & set(mg.nlargest(100, 'logitW')['cid']))}")
    rc = spearmanr(out["pctW"], out["pctC"], nan_policy="omit")[0]
    t50 = len(set(out.nsmallest(50, "rank_W")["cid"]) & set(out.nsmallest(50, "rank_C")["cid"]))
    t100 = len(set(out.nsmallest(100, "rank_W")["cid"]) & set(out.nsmallest(100, "rank_C")["cid"]))
    print(f"vendor table ({len(out)}): Spearman(W, C) {rc:.3f}; top-50 overlap {t50}; top-100 overlap {t100}; compounds in both top-100 lists {int(out['top100_both'].sum())}")
    (R / "e212_production_info.json").write_text(json.dumps(dict(heldout_W_share_ge90=share_w, heldout_C_share_ge90=share_c, heldout_reading=held_reading, families=len(store), pool_positives=int(n_orig), vkey=vkey, w_ranking='bag8', w_for_C='bag' if use_bag else 'single', u_bag=u_bag, coef=dict(zip(names_, map(float, meta.coef_[0]))), status="C NOT CONFIRMED"), indent=1))
    print("wrote reports\\phase3_table_newC2.csv, e212_production_info.json, e212_heldout_negatives.csv; C stays NOT CONFIRMED: use both rankings (rank_best) for any CRO selection")


if __name__ == "__main__":
    main()
