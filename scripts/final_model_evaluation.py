#!/usr/bin/env python
"""
FINAL MODEL EVALUATION (not an experiment: no declaration, no prediction, no gate, no verdict). Records the state of the production models AS THEY ARE NOW: the bagged W (models\\w_production_v3.joblib) and C (models\\c_production_v2.joblib), from
  LAYER A  grouped 60/40 split of the pooled positives (E179 splitting rule: whole Butina 0.60 groups until the training share reaches 60 %), recomputed for the production bagged W AND for C (C's meta-model is trained on inner grouped-fold out-of-fold signals of the training side only) and for the plain-property BASE; --a-repeats repeats (default 5).
  LAYER B  leave-one-family-out (LOFO) over all families of the CURRENT pool (E212 pool: E196 families + E185_ALL + Biohaven2023c, Lundbeck, Ono), recomputed for the production bagged W and for C (nested leave-one-group-out meta-model, as E196).
  PANEL    the screening drug panel of E198 (reports\\e198_known_drug_panel.csv, 55 compounds) re-scored with the current production files.
  STAMP    sha256, size and date of the production models, the vendor table and the result files.
The metric in both layers is the E179/E196 one: per positive, the share of its 50 property-matched MLSMR decoys it outscores (percentile of the model score against the MLSMR set), cluster-weighted mean (each Butina 0.60 group of positives counts equally). Which W input and u source the production C uses is read from reports\\e196_result.json, exactly as e212 does. Nothing is trained for production; no production file or earlier result is changed. The pool, the features and the fits are the E212 code (this file embeds its setup unchanged).

COMMANDS (project root; each takes --tag)
  python scripts\\final_model_evaluation.py layers --tag V1 --workers 8 [--layers AB] [--a-repeats 5] [--inner-folds 4]    long run (hours); RESUMABLE: re-run the same command with the same --tag after an interruption; caches reports\\final_layerA_cache_<tag>.pkl, final_layerB_cache_<tag>.pkl
  python scripts\\final_model_evaluation.py panel  --tag V1 --workers 8                                                 minutes; writes reports\\final_panel_scores.csv and final_panel_<tag>.json
  python scripts\\final_model_evaluation.py report --tag V1                                                            stamps + assembles reports\\final_evaluation_<tag>.json and .md (also prints the stored E179 / E196 numbers for reference)
Needs the same files as e212_retrain_pool.py (data\\processed, reports\\, bindingdb candidates, e166/e167/e171/e172/e185/e187-e208 rows files, e196_result.json) and chemprop checkpoints for the GF scorer (reports\\e69_work). Refuses to overwrite a finished tag.
CAVEATS (printed in the output): recomputed on the current pool, so not comparable one-to-one with E179 (single-W recipe, older pool) or E196; the E208 trained inactives are in every W fit; no gate or verdict; C remains NOT CONFIRMED. NOT TESTED ON REAL DATA when written: the first run may need a debug round.
"""
from __future__ import annotations
import argparse, datetime, hashlib, json, sys
from pathlib import Path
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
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
R = ROOT / "reports"
M = ROOT / "models"
TH = 0.45
LOG = []


def say(s=""):
    print(s, flush=True); LOG.append(s)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def stamp(paths):
    out = {}
    for p in paths:
        p = Path(p)
        out[p.name] = dict(exists=True, bytes=p.stat().st_size, modified=datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"), sha256=sha(p)) if p.exists() else dict(exists=False)
    return out


def layers_main(a):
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

    # =====================================================================================
    # FINAL EVALUATION: Layer B (LOFO) and Layer A (grouped 60/40) for the production W (bagged) and C, on the CURRENT pool
    # (everything above this line is the E212 setup, unchanged; the E196 reading decides which W input / u source the production C uses)
    # =====================================================================================
    import pickle, time
    tag = a.tag
    res196 = json.loads((R / "e196_result.json").read_text())
    use_bag = res196["w_input"] == "bag"
    vkey = "s" if not use_bag else ("bu" if res196["u_source"] == "bag" else "b")
    print(f"E196 reading: {res196['reading']} -> production W {'bagged' if use_bag else 'single'}, feature variant {vkey}", flush=True)
    need = {"s": dict(single=True, sub=True, bag=False), "b": dict(single=False, sub=True, bag=True), "bu": dict(single=False, sub=False, bag=True)}[vkey]
    wname = "W_bagged" if use_bag else "W_single"
    fam_pos = np.array([famv[i] for i in range(n_orig)])
    fams = sorted(set(fam_pos))
    fc_ = pd.Series(fam_pos).value_counts()
    print(f"pool positives {n_orig}; families {len(fams)}: " + ", ".join(f"{k} {v}" for k, v in fc_.items()), flush=True)

    def lean_features(ids, tr):
        """only the pass-1 signals the production variant needs (same code as e212 fold_features, no unused fits)"""
        ids = np.asarray(ids); ff = {}
        if need["single"]:
            pred = train_one(tr); s_pool = pred(Xmls); srt = np.sort(s_pool)
            ff["pws_pool"], ff["pws_pos"] = pct_of(srt, s_pool), pct_of(srt, pred(Xlit[ids]))
        if need["sub"]:
            mem_pool, mem_pos = [], []
            for _ in range(a.members):
                sub = rng.choice(tr, int(0.8 * len(tr)), replace=False)
                pm = train_one(sub); sp_ = pm(Xmls); sr_ = np.sort(sp_)
                mem_pool.append(pct_of(sr_, sp_)); mem_pos.append(pct_of(sr_, pm(Xlit[ids])))
            ff["us_pool"], ff["us_pos"] = np.std(mem_pool, axis=0), np.std(mem_pos, axis=0)
        if need["bag"]:
            bag = fit_models(tr, True)
            Lp, Lq = member_logits(bag, Xmls), member_logits(bag, Xlit[ids])
            bm = Lp.mean(axis=0); bsrt = np.sort(bm)
            ff["pwb_pool"], ff["pwb_pos"] = pct_of(bsrt, bm), pct_of(bsrt, Lq.mean(axis=0))
            ff["ub_pool"] = np.std([pct_of(np.sort(Lp[i_]), Lp[i_]) for i_ in range(Lp.shape[0])], axis=0)
            ff["ub_pos"] = np.std([pct_of(np.sort(Lp[i_]), Lq[i_]) for i_ in range(Lp.shape[0])], axis=0)
        tfp = [pfp[j] for j in tr]
        ff["ml_pool"] = np.array([max(DataStructs.BulkTanimotoSimilarity(fp_, tfp)) for fp_ in mls_fp])
        ff["ml_pos"] = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], tfp)) for i in ids])
        g_raw = np.asarray(gf([pool[i] for i in ids]), float)
        ff["pg_pos"] = np.where(np.isfinite(g_raw), pctg(g_raw), 0.5)
        ff["mh_pos"] = msh_pool[ids]
        return ff

    def parts(ff):
        """(W percentile of the MLSMR set, W percentile of the positives, u of the MLSMR set, u of the positives) for the production variant"""
        if vkey == "s": return ff["pws_pool"], ff["pws_pos"], ff["us_pool"], ff["us_pos"]
        if vkey == "b": return ff["pwb_pool"], ff["pwb_pos"], ff["us_pool"], ff["us_pos"]
        return ff["pwb_pool"], ff["pwb_pos"], ff["ub_pool"], ff["ub_pos"]

    def variant_blocks(ff, dsel):
        pwp, pwq, up, uq = parts(ff)
        return dict(Fp=feat_mat(pwq, ff["pg_pos"], ff["mh_pos"], ff["ml_pos"], uq),
                    Fd=feat_mat(pwp[dsel], pg_pool[dsel], msh_mls[dsel], ff["ml_pool"][dsel], up[dsel]))

    def fit_meta(blocks):
        Xs, ys, ws = [], [], []
        for Fp_, Fd_ in blocks:
            Xs += [Fp_, Fd_]; ys += [np.ones(len(Fp_)), np.zeros(len(Fd_))]
            ws += [np.full(len(Fp_), 1.0 / len(Fp_)), np.full(len(Fd_), 1.0 / len(Fd_))]
        Xs, ys, ws = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
        sc_m = StandardScaler().fit(Xs)
        return sc_m, LogisticRegression(C=1.0, max_iter=2000).fit(sc_m.transform(Xs), ys, sample_weight=ws)

    def c_percentiles(sc_m, meta, pwp, up, ml_pool, Fp):
        cm_pool = meta.decision_function(sc_m.transform(feat_mat(pwp, pg_pool, msh_mls, ml_pool, up)))
        cm_pos = meta.decision_function(sc_m.transform(Fp))
        srt = np.sort(cm_pool)
        return pct_of(srt, cm_pool), pct_of(srt, cm_pos)

    out = dict(tag=tag, created=time.strftime("%Y-%m-%dT%H:%M:%S"), production_variant=vkey, production_W=wname, e196_reading=res196["reading"], n_pool_positives=int(n_orig), n_families=len(fams))
    t_start = time.time()

    # ---------------- LAYER B: leave-one-family-out (nested leave-one-group-out meta-model) ----------------
    if "B" in a.layers:
        cache = R / f"final_layerB_cache_{tag}.pkl"
        store = pickle.load(open(cache, "rb")) if cache.exists() else {}
        print(f"\n=== LAYER B: leave-one-family-out, {len(fams)} families ({len(store)} already in the cache) ===", flush=True)
        done_now = 0
        for k_, f_ in enumerate(fams):
            if f_ in store: continue
            t0 = time.time()
            ids = np.where(fam_pos == f_)[0]
            tr = lofo_prep(f_, ids)
            ff = lean_features(ids, tr)
            dsel = np.random.default_rng(SEED + 5000 + k_).choice(len(mls), n_dec, replace=False)
            own = decoys(ids)
            idk = np.array([j for j in range(len(ids)) if own[j] is not None])
            b0p = float(np.nanmean(shares_of(own, b0s([pool[i] for i in ids]), mls_b)[idk])) if len(idk) else float("nan")
            evalble = bool(len(idk) >= 0.7 * len(ids) and len(idk) > 0 and 0.42 <= b0p <= 0.58)
            lab = np.asarray(butina([pool[i] for i in ids], 0.60)[0]) if len(ids) > 1 else np.zeros(1, int)
            pwp, pwq, up, uq = parts(ff)
            store[f_] = dict(n=len(ids), grp=groupof(f_), V=variant_blocks(ff, dsel), own=own, idk=idk, lab=lab, evalble=evalble, b0p=b0p,
                             pw_pool=pwp.astype(np.float32), pw_pos=pwq, u_pool=up.astype(np.float32), ml_pool=ff["ml_pool"].astype(np.float32))
            pickle.dump(store, open(cache, "wb")); done_now += 1
            left = len(fams) - len(store)
            print(f"  pass 1 {f_:30s} n={len(ids):3d} evaluable={evalble}  {time.time() - t0:5.0f}s  ({left} families left, about {left * (time.time() - t_start) / max(done_now, 1) / 3600:.1f} h)", flush=True)
        rows = []
        for f_ in fams:
            S = store[f_]
            blocks = [(store[g_]["V"]["Fp"], store[g_]["V"]["Fd"]) for g_ in fams if store[g_]["grp"] != S["grp"]]
            sc_m, meta = fit_meta(blocks)
            cp, cq = c_percentiles(sc_m, meta, S["pw_pool"].astype(float), S["u_pool"].astype(float), S["ml_pool"].astype(float), S["V"]["Fp"])
            idk, lab, own = S["idk"], S["lab"], S["own"]
            shw, shc = shares_of(own, S["pw_pos"], S["pw_pool"].astype(float)), shares_of(own, cq, cp)
            r = dict(family=f_, n=S["n"], matched=len(idk), B0_plain=S["b0p"], evaluable=S["evalble"], W=cw_mean(shw, lab, idk) if len(idk) else float("nan"), C=cw_mean(shc, lab, idk) if len(idk) else float("nan"))
            r["C_minus_W"] = r["C"] - r["W"]; rows.append(r)
            print(f"  {f_:30s} n={r['n']:3d} ev={str(r['evaluable']):5s} W {r['W']:.3f}  C {r['C']:.3f}  C-W {r['C_minus_W']:+.3f}", flush=True)
        T = pd.DataFrame(rows); T.to_csv(R / f"final_layerB_table_{tag}.csv", index=False)
        E = T[T["evaluable"]]; hb = dict(n_families=int(len(T)), n_evaluable=int(len(E)))
        for c_ in ("W", "C"):
            v = E[c_].dropna()
            hb[c_] = dict(median=float(v.median()), mean=float(v.mean()), min=float(v.min()), share_ge_065=float((v >= 0.65).mean()), share_ge_070=float((v >= 0.70).mean()), n=int(len(v)))
        d_ = E["C_minus_W"].dropna().to_numpy(); r_ = np.random.default_rng(SEED + 9)
        bs_ = np.array([d_[r_.integers(0, len(d_), len(d_))].mean() for _ in range(5000)]) if len(d_) >= 2 else np.array([np.nan])
        hb["C_minus_W"] = dict(median=float(np.median(d_)), mean=float(d_.mean()), worst=float(d_.min()), n_better=int((d_ > 0).sum()), n=int(len(d_)), mean_ci95=[float(np.percentile(bs_, 2.5)), float(np.percentile(bs_, 97.5))])
        inf = E[E["W"] < 0.90]; di = inf["C_minus_W"].to_numpy()
        hb["informative_W_lt_090"] = dict(n=int(len(inf)), families=list(inf["family"]), mean_C_minus_W=float(di.mean()) if len(di) else float("nan"))
        out["layer_B"] = dict(headline=hb, per_family=rows)
        print("\nLAYER B headline (evaluable families): " + json.dumps(hb, default=str), flush=True)

    # ---------------- LAYER A: grouped 60/40 split of the pooled positives (E179 splitting rule) ----------------
    if "A" in a.layers:
        cacheA = R / f"final_layerA_cache_{tag}.pkl"
        storeA = pickle.load(open(cacheA, "rb")) if cacheA.exists() else {}
        labp = np.asarray(butina(pool[:n_orig], 0.60)[0])
        print(f"\n=== LAYER A: grouped 60/40 splits (Butina 0.60 groups, E179 rule), {a.a_repeats} repeats, inner {a.inner_folds}-fold grouped meta-training ===", flush=True)
        for rep in range(a.a_repeats):
            if rep in storeA: continue
            t0 = time.time()
            gs = np.random.default_rng(SEED + rep).permutation(np.unique(labp))
            tr_g, acc = [], 0
            for g_ in gs:
                if acc < 0.6 * n_orig:
                    tr_g.append(g_); acc += int((labp == g_).sum())
            tr = np.where(np.isin(labp, tr_g))[0]; te = np.where(~np.isin(labp, tr_g))[0]
            te_fp = [pfp[j] for j in te]
            tr = tr[np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], te_fp)) for i in tr]) < 0.70]
            ff = lean_features(te, tr)
            dsel = np.random.default_rng(SEED + 7000 + rep).choice(len(mls), n_dec, replace=False)
            Vte = variant_blocks(ff, dsel)
            own = decoys(te); idk = np.array([j for j in range(len(te)) if own[j] is not None]); lab = labp[te]
            pwp, pwq, up, uq = parts(ff)
            shw = shares_of(own, pwq, pwp)
            shb = shares_of(own, base.predict_proba(Xlit[te])[:, 1], base_pool)
            g_tr = grp[tr]; K = min(a.inner_folds, len(np.unique(g_tr)))
            blocks = []
            for a_i, b_i in GroupKFold(K).split(tr, groups=g_tr):
                ids_in, tr_in = tr[b_i], tr[a_i]
                in_fp = [pfp[j] for j in ids_in]
                tr_in = tr_in[np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], in_fp)) for i in tr_in]) < 0.70]
                ff_in = lean_features(ids_in, tr_in)
                ds_in = rng.choice(len(mls), n_dec, replace=False)
                vb = variant_blocks(ff_in, ds_in); blocks.append((vb["Fp"], vb["Fd"]))
            sc_m, meta = fit_meta(blocks)
            cp, cq = c_percentiles(sc_m, meta, pwp, up, ff["ml_pool"], Vte["Fp"])
            shc = shares_of(own, cq, cp)
            r = dict(repeat=rep, n_train=int(len(tr)), n_test=int(len(te)), test_share=float(len(te) / n_orig), matched=int(len(idk)), W=cw_mean(shw, lab, idk), C=cw_mean(shc, lab, idk), BASE=cw_mean(shb, lab, idk))
            r["C_minus_W"] = r["C"] - r["W"]
            storeA[rep] = dict(row=r, per=pd.DataFrame(dict(repeat=rep, family=[famv[i] for i in te], smiles=[pool[i] for i in te], group=lab, W=shw, C=shc, BASE=shb)))
            pickle.dump(storeA, open(cacheA, "wb"))
            print(f"  60/40 repeat {rep}: train {r['n_train']} test {r['n_test']} (test share {r['test_share']:.2f}, matched {r['matched']})  W {r['W']:.3f}  C {r['C']:.3f}  BASE {r['BASE']:.3f}  C-W {r['C_minus_W']:+.3f}   {time.time() - t0:.0f}s", flush=True)
        ra = pd.DataFrame([storeA[k_]["row"] for k_ in sorted(storeA)])
        pd.concat([storeA[k_]["per"] for k_ in sorted(storeA)]).to_csv(R / f"final_layerA_rows_{tag}.csv", index=False)
        la = dict(split="60/40", repeats=int(len(ra)), per_repeat=ra.to_dict("records"))
        for c_ in ("W", "C", "BASE", "C_minus_W"):
            la[c_] = dict(mean=float(ra[c_].mean()), sd=float(ra[c_].std(ddof=0)), min=float(ra[c_].min()), max=float(ra[c_].max()))
        out["layer_A"] = la
        print("\nLAYER A 60/40 headline: " + json.dumps({k_: la[k_] for k_ in ("repeats", "W", "C", "BASE", "C_minus_W")}, default=str), flush=True)

    out["elapsed_hours"] = float((time.time() - t_start) / 3600)
    out["caveats"] = [
        "Recomputed on the CURRENT pool (E212): the numbers are not comparable one-to-one with E179 (single-W recipe, older pool) or E196 (pool of that date).",
        "Layer A: C's meta-model is trained on inner grouped-fold out-of-fold signals of the training side only; the test side never enters W or C training. Splits follow the E179 rule (whole Butina 0.60 groups until the training share reaches 60 %); the actual test share is printed per repeat.",
        "Layer B: nested leave-one-group-out meta-model as E196; the E208 trained inactives (E212 NEG_X) are part of every W fit, including folds for the Biohaven families (same recipe as E212; a possible small same-series negative leak for those families).",
        "No gate is applied; no verdict is assigned; C remains NOT CONFIRMED.",
    ]
    outj = R / f"final_layers_{tag}.json"
    if outj.exists(): raise SystemExit(f"{outj.name} exists: use a new --tag (cache files are kept; nothing overwritten)")
    outj.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"\nwritten {outj.name} (+ final_layerB_table / final_layerA_rows csv)", flush=True)


def cw(vals, grp):
    """cluster-weighted mean: mean over groups of the within-group mean (NaN rows dropped)."""
    d = pd.DataFrame(dict(v=np.asarray(vals, float), g=np.asarray(grp))).dropna()
    return float(d.groupby("g")["v"].mean().mean()) if len(d) else float("nan")

def headline(T, cols):
    E = T[T["evaluable"].astype(str).str.lower().isin(["true", "1"])]
    res = {"n_families_total": int(len(T)), "n_evaluable": int(len(E))}
    for c in cols:
        if c not in E.columns: continue
        v = pd.to_numeric(E[c], errors="coerce").dropna()
        res[c] = dict(median=float(v.median()), mean=float(v.mean()), min=float(v.min()), share_ge_065=float((v >= 0.65).mean()), share_ge_070=float((v >= 0.70).mean()), n=int(len(v)))
    return res, E

def diffs(E, pairs):
    out = {}
    for a, b in pairs:
        if a in E.columns and b in E.columns:
            d = pd.to_numeric(E[a], errors="coerce") - pd.to_numeric(E[b], errors="coerce")
            out[f"{a} - {b}"] = dict(median=float(d.median()), mean=float(d.mean()), worst=float(d.min()), n_better=int((d > 0).sum()), n=int(d.notna().sum()))
    return out

def stored_layer_a():
    f = R / "e179_layerA_rows.csv"
    say("=== LAYER A (grouped split of the pooled positives; E179 recipe W vs BASE) ===")
    if not f.exists():
        say(f"NOT AVAILABLE: {f.name} not found (python scripts\\e179_lofo_all.py --layers A --workers 8 writes it)"); return dict(available=False)
    d = pd.read_csv(f)
    d["ratio"] = d["layer"].str.extract(r"A(\d+)_")[0]; d["rep"] = d["layer"].str.extract(r"_(\d+)$")[0]
    rows = []
    for ratio, g in d.groupby("ratio"):
        per = [(cw(h["W"], h["group"]), cw(h["BASE"], h["group"])) for _, h in g.groupby("rep")]
        a = np.array(per)
        rows.append(dict(split=f"{ratio}/{100 - int(ratio)}", repeats=len(a), W_mean=float(a[:, 0].mean()), W_sd=float(a[:, 0].std()), BASE_mean=float(a[:, 1].mean()), W_minus_BASE=float((a[:, 0] - a[:, 1]).mean())))
        say(f"  {rows[-1]['split']}: repeats {len(a)}  W {a[:, 0].mean():.3f} (SD {a[:, 0].std():.3f})  BASE {a[:, 1].mean():.3f}  W-BASE {rows[-1]['W_minus_BASE']:+.3f}")
    say("  (recomputed from the rows file as the mean over clusters; the logged E179 numbers are the reference if the last digit differs)")
    say("  (this stored Layer A covers the single-W recipe only; Layer A for the bagged W and C is the recomputed section above)")
    return dict(available=True, splits=rows, note="single-W recipe only; see the recomputed Layer A for bagged W and C")

def stored_layer_b():
    say("\n=== LAYER B (leave-one-family-out) ===")
    out = {}
    f = R / "e196_table.csv"
    if f.exists():
        T = pd.read_csv(f)
        cols = ["Ws", "Wb", "Cs", "Cb", "Cbu"]
        h, E = headline(T, cols)
        say("NOTE: the E196 LOFO table was computed on the pool as it was at E196; E212 later added families (Biohaven2023c, Lundbeck, Ono, E208 inactives) to the production fit and did not redo this table. The production files are therefore described by the E196 LOFO numbers plus the E212 held-out check in e212_production_info.json.")
        say(f"E196 table (single W = Ws, bagged W = Wb, C on single W = Cs, C on bagged W = Cb, C with bagged u = Cbu): {h['n_evaluable']} evaluable of {h['n_families_total']} families")
        for c in cols:
            if c in h: say(f"  {c:4s} median {h[c]['median']:.3f}  mean {h[c]['mean']:.3f}  min {h[c]['min']:.3f}  >= 0.65 {h[c]['share_ge_065']:.0%}  >= 0.70 {h[c]['share_ge_070']:.0%}")
        dd = diffs(E, [("Wb", "Ws"), ("Cb", "Wb"), ("Cb", "Cs"), ("Cbu", "Cb")])
        for k, v in dd.items(): say(f"  {k:10s} median {v['median']:+.3f}  mean {v['mean']:+.3f}  worst {v['worst']:+.3f}  better in {v['n_better']}/{v['n']} families")
        say("  per family (evaluable): family, n, " + ", ".join(cols))
        for _, r in E.iterrows(): say(f"    {str(r['family'])[:30]:30s} n={int(r['n']):3d} " + " ".join(f"{c} {float(r[c]):.3f}" for c in cols if c in E.columns))
        out["e196"] = dict(headline=h, differences=dd, per_family=E[["family", "n"] + [c for c in cols if c in E.columns]].to_dict("records"))
    else:
        say(f"NOT AVAILABLE: {f.name} not found (python scripts\\e196_bagw_under_c.py writes it)"); out["e196"] = dict(available=False)
    f = R / "e179_lofo_summary.csv"
    if f.exists():
        T = pd.read_csv(f)
        h, E = headline(T, ["W", "BASE"])
        say(f"\nE179 LOFO summary (recipe W vs BASE): {h['n_evaluable']} evaluable of {h['n_families_total']} families")
        for c in ("W", "BASE"):
            if c in h: say(f"  {c:4s} median {h[c]['median']:.3f}  mean {h[c]['mean']:.3f}  min {h[c]['min']:.3f}  >= 0.65 {h[c]['share_ge_065']:.0%}  >= 0.70 {h[c]['share_ge_070']:.0%}")
        out["e179"] = dict(headline=h, differences=diffs(E, [("W", "BASE")]))
    else:
        say(f"\nE179 LOFO summary: {f.name} not found (skipped)"); out["e179"] = dict(available=False)
    return out

def panel(workers):
    """Re-score the known-drug panel with the CURRENT production file (same method as E198)."""
    import joblib
    from rdkit import Chem, DataStructs, RDLogger
    from sklearn.metrics import roc_auc_score
    from chem_utils import standardize
    from chembl_variant_eval import addcol
    from common import DIRS
    from icagen_eval import MG
    from train_hts_models import compute_features
    from transfer_chembl_test import dev_features, matrix
    from gf_followup_eval import GF
    RDLogger.DisableLog("rdApp.*")
    say("\n=== SCREENING DRUG PANEL (current production files) ===")
    mp = M / "c_production_v2.joblib"
    if not mp.exists(): say(f"NOT AVAILABLE: {mp} not found"); return dict(available=False)
    Mod = joblib.load(mp)
    panel = pd.read_csv(R / "e198_known_drug_panel.csv")
    smi = []
    for s_ in panel["smiles"]:
        m_ = standardize(s_); smi.append(Chem.MolToSmiles(m_) if m_ is not None else None)
    panel["smiles_std"] = smi; panel = panel[panel["smiles_std"].notna()].reset_index(drop=True); smi = list(panel["smiles_std"])
    sp = pd.read_csv(DIRS["processed"] / "hts_split.csv"); dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    counts, desc = dev_features(dev, workers); keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    cc, dd = compute_features(smi, workers); Xn = matrix(cc, dd, keep)
    lg = lambda p_: np.log(np.clip(p_, 0.005, 0.995) / (1 - np.clip(p_, 0.005, 0.995)))
    lgit = lambda p_: np.log(np.clip(p_, 1e-6, 1 - 1e-6) / (1 - np.clip(p_, 1e-6, 1 - 1e-6)))
    pct_of = lambda srt, v: (np.searchsorted(srt, v, "left") + np.searchsorted(srt, v, "right")) / (2.0 * len(srt))
    def member_logits(ms, Xm):
        Z = addcol(Xm, np.zeros(Xm.shape[0])); return np.vstack([lgit(m.predict_proba(Z)[:, 1]) for m in ms])
    def feat_mat(pw, pg, mh, ml, u):
        lw, lgf = lg(pw), lg(pg); return np.c_[lw, lgf, mh, ml, u, lw * ml, lgf * (mh - ml)]
    Ln = member_logits(Mod["prod"], Xn); lw = Ln.mean(axis=0); pw = pct_of(Mod["w_srt"], lw)
    pwB = pct_of(Mod["wB_srt"], member_logits(Mod["prodB"], Xn).mean(axis=0))
    if Mod["u_bag"]: u = np.std([pct_of(Mod["mem_srts"][i_], Ln[i_]) for i_ in range(Ln.shape[0])], axis=0)
    else:
        Ls = member_logits(Mod["subs"], Xn); u = np.std([pct_of(Mod["mem_srts"][i_], Ls[i_]) for i_ in range(Ls.shape[0])], axis=0)
    gf = GF(R, workers); g_raw = np.asarray(gf(smi), float); pg = np.where(np.isfinite(g_raw), pct_of(Mod["g_sorted"], g_raw), 0.5)
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in smi]
    pool_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in Mod["pool"]]
    dpos_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in Mod["dpos_smiles"] if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None]
    mh = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, dpos_fp)) for f_ in fps]); ml = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, pool_fp)) for f_ in fps])
    cm = Mod["meta"].decision_function(Mod["sc_m"].transform(feat_mat(pw, pg, mh, ml, u))); pc = pct_of(Mod["c_srt"], cm)
    panel["pctW"], panel["pctC"], panel["pctGF"], panel["pctW_single"] = pwB, pc, pg, pw
    panel["maxsim_pool"], panel["maxsim_HTS"] = ml, mh; panel["trained"] = (ml >= 0.70) | (mh >= 0.70)
    panel["rank_W"] = panel["pctW"].rank(ascending=False, method="first").astype(int); panel["rank_C"] = panel["pctC"].rank(ascending=False, method="first").astype(int)
    panel.to_csv(R / "final_panel_scores.csv", index=False)
    say(f"panel {len(panel)} compounds, {int(panel['trained'].sum())} flagged TRAINED (in-sample); written reports\\final_panel_scores.csv")
    res = {}
    for tag, sub in (("ALL", np.ones(len(panel), bool)), ("NOT_TRAINED", ~panel["trained"].to_numpy())):
        d = panel[sub]; o = d["role"].isin(["A", "B"]).to_numpy(); oa = (d["role"] == "A").to_numpy(); ne = d["role"].isin(["BLK", "AED", "DRUG"]).to_numpy()
        say(f"\n{tag}: openers {int(o.sum())} (A {int(oa.sum())}), non-openers {int(ne.sum())}"); res[tag] = dict(openers=int(o.sum()), openers_A=int(oa.sum()), non_openers=int(ne.sum()))
        if o.sum() == 0 or ne.sum() == 0: say("  nothing to compare"); continue
        for sc in ("pctW", "pctC", "pctGF"):
            v = d[sc].to_numpy(); auc = roc_auc_score(np.r_[np.ones(int(o.sum())), np.zeros(int(ne.sum()))], np.r_[v[o], v[ne]])
            aucA = roc_auc_score(np.r_[np.ones(int(oa.sum())), np.zeros(int(ne.sum()))], np.r_[v[oa], v[ne]]) if oa.sum() and ne.sum() else float("nan")
            r = dict(auc_openers=float(auc), auc_A_only=float(aucA), openers_ge_095=float((v[o] >= 0.95).mean()), openers_ge_090=float((v[o] >= 0.90).mean()), median_openers=float(np.median(v[o])), nonopeners_ge_090=float((v[ne] >= 0.90).mean()))
            res[tag][sc] = r
            say(f"  {sc:6s} AUC {auc:.3f} (A only {aucA:.3f}); openers >= 0.95 {r['openers_ge_095']:.2f}, >= 0.90 {r['openers_ge_090']:.2f}, median {r['median_openers']:.3f}; non-openers >= 0.90 {r['nonopeners_ge_090']:.2f}")
    return dict(available=True, n=int(len(panel)), n_trained=int(panel["trained"].sum()), results=res)

FILES_STAMP = ["models/c_production_v2.joblib", "models/w_production_v3.joblib", "reports/phase3_table_newC2.csv", "reports/e212_production_info.json", "reports/e196_result.json", "reports/e196_table.csv", "reports/e179_layerA_rows.csv", "reports/e179_lofo_summary.csv", "reports/e198_known_drug_panel.csv"]


def report(tag):
    outj, outm = R / f"final_evaluation_{tag}.json", R / f"final_evaluation_{tag}.md"
    if outj.exists() or outm.exists(): raise SystemExit(f"{outj.name} exists: use a new --tag")
    say(f"FINAL MODEL EVALUATION RECORD, tag {tag}, {datetime.datetime.now().isoformat(timespec='minutes')}")
    say("Not an experiment: no declaration, no prediction, no gate, no verdict. Production = bagged W (w_production_v3) and C (c_production_v2). C remains NOT CONFIRMED (earlier logged status).\n")
    st = stamp([ROOT / f for f in FILES_STAMP]); say("STAMP (sha256 first 16 / bytes):")
    for k, v in st.items(): say(f"  {k:32s} " + (f"{v['sha256'][:16]}  {v['bytes']:>12,}  {v['modified']}" if v["exists"] else "NOT FOUND"))
    rep = dict(tag=tag, created=datetime.datetime.now().isoformat(timespec="seconds"), stamp=st)
    fl = R / f"final_layers_{tag}.json"
    if fl.exists():
        L = json.loads(fl.read_text()); rep["layers"] = L
        say(f"\nRECOMPUTED ON THE CURRENT POOL ({L['n_pool_positives']} positives, {L['n_families']} families); production W = {L['production_W']}, feature variant {L['production_variant']}; E196 reading: {L['e196_reading']}; run time {L['elapsed_hours']:.1f} h")
        if "layer_A" in L:
            A = L["layer_A"]; say(f"\n=== LAYER A (grouped {A['split']}, {A['repeats']} repeats; cluster-weighted share of matched decoys outscored) ===")
            for k in ("W", "C", "BASE", "C_minus_W"): say(f"  {k:10s} mean {A[k]['mean']:+.3f}  SD {A[k]['sd']:.3f}  range {A[k]['min']:+.3f} .. {A[k]['max']:+.3f}")
            for r in A["per_repeat"]: say(f"    repeat {r['repeat']}: train {r['n_train']} test {r['n_test']} (share {r['test_share']:.2f}) W {r['W']:.3f} C {r['C']:.3f} BASE {r['BASE']:.3f}")
        if "layer_B" in L:
            B = L["layer_B"]["headline"]; say(f"\n=== LAYER B (leave-one-family-out): {B['n_evaluable']} evaluable of {B['n_families']} families ===")
            for k in ("W", "C"): say(f"  {k:2s} median {B[k]['median']:.3f}  mean {B[k]['mean']:.3f}  min {B[k]['min']:.3f}  >= 0.65 {B[k]['share_ge_065']:.0%}  >= 0.70 {B[k]['share_ge_070']:.0%}")
            d = B["C_minus_W"]; say(f"  C - W: median {d['median']:+.3f}  mean {d['mean']:+.3f} (95 % family-bootstrap {d['mean_ci95'][0]:+.3f} .. {d['mean_ci95'][1]:+.3f})  worst {d['worst']:+.3f}  C better in {d['n_better']}/{d['n']} families")
            i = B["informative_W_lt_090"]; say(f"  families with W < 0.90: {i['n']} ({', '.join(i['families'])}); mean C - W there {i['mean_C_minus_W']:+.3f}")
            say("  per family (evaluable first): family, n, W, C")
            for r in sorted(L["layer_B"]["per_family"], key=lambda r: (not r["evaluable"], r["family"])): say(f"    {str(r['family'])[:30]:30s} n={int(r['n']):3d} ev={str(r['evaluable']):5s} W {r['W']:.3f}  C {r['C']:.3f}")
        for c in L["caveats"]: say("  CAVEAT: " + c)
    else:
        say(f"\nLAYERS: {fl.name} not found (run the layers command with this tag)"); rep["layers"] = dict(available=False)
    fp = R / f"final_panel_{tag}.json"
    if fp.exists():
        P = json.loads(fp.read_text()); rep["panel"] = P
        say(f"\n=== SCREENING DRUG PANEL ({P['n']} compounds, {P['n_trained']} flagged TRAINED) ===")
        for g, r in P["results"].items():
            say(f"  {g}: openers {r['openers']} (A {r['openers_A']}), non-openers {r['non_openers']}")
            for sc in ("pctW", "pctC", "pctGF"):
                if sc in r: q = r[sc]; say(f"    {sc:6s} AUC {q['auc_openers']:.3f} (A only {q['auc_A_only']:.3f}); openers >= 0.95 {q['openers_ge_095']:.2f}, >= 0.90 {q['openers_ge_090']:.2f}, median {q['median_openers']:.3f}; non-openers >= 0.90 {q['nonopeners_ge_090']:.2f}")
    else:
        say(f"\nPANEL: {fp.name} not found (run the panel command with this tag)"); rep["panel"] = dict(available=False)
    say("\n--- REFERENCE: stored earlier results (older pool / single-W recipe), not recomputed here ---")
    rep["stored_layer_a"] = stored_layer_a(); rep["stored_layer_b"] = stored_layer_b()
    outj.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    outm.write_text("```\n" + "\n".join(LOG) + "\n```\n", encoding="utf-8")
    say(f"\nwritten {outj.name} and {outm.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    l = sp.add_parser("layers"); l.add_argument("--tag", required=True); l.add_argument("--workers", type=int, default=4); l.add_argument("--layers", default="AB", choices=["A", "B", "AB"])
    l.add_argument("--a-repeats", type=int, default=5); l.add_argument("--inner-folds", type=int, default=4); l.add_argument("--members", type=int, default=5); l.add_argument("--quick", action="store_true")
    p = sp.add_parser("panel"); p.add_argument("--tag", required=True); p.add_argument("--workers", type=int, default=4)
    r = sp.add_parser("report"); r.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.cmd == "layers":
        for k, v in dict(source="chembl", drop_borderline=False, folds=6, min_pos=8, caliper=0.10, merge_angelini=True).items(): setattr(a, k, v)
        outj = R / f"final_layers_{a.tag}.json"
        if outj.exists(): raise SystemExit(f"{outj.name} exists: use a new --tag")
        layers_main(a)
    elif a.cmd == "panel":
        fp = R / f"final_panel_{a.tag}.json"
        if fp.exists(): raise SystemExit(f"{fp.name} exists: use a new --tag")
        res = panel(a.workers); fp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8"); say(f"written {fp.name}")
    else:
        report(a.tag)


if __name__ == "__main__":
    main()
