#!/usr/bin/env python
"""
E188 (declared in docs/experiment_log.md BEFORE it is run): BAND ROUTER between recipe W and the graph model GF, scored ONCE on locked external families.
Router (fixed now): per compound, band from the max Tanimoto (Morgan r2, 2048) to the training positives of the fold (dev-HTS positives + pool positives left after the 0.70 removal): IN (>= 0.50) -> percentile of W; BORDER (0.35-0.50) -> 0.5 * pctW + 0.5 * pctGF; OUT (< 0.35) -> pctGF. Percentiles are taken against the MLSMR pool of the fold, as in E183. Other arms (descriptive): W, GF, MIX (E183 rule), ROUTE (E183 rule).
Modes: --mode locked (default) scores each locked family once (training = the 17-family E179b pool minus compounds >= 0.70 to the locked family; locked families are never in the training pool; the script refuses to rerun unless --force-rescore); --mode dev repeats the E183 leave-one-family-out over the 17 families (the router was designed AFTER those results, so dev is descriptive only).
Locked families (files in reports\\): LOCKED_Biohaven2023 = e187_biohaven_wo2023133256_rows.csv (primary), LOCKED_Zhimeng2022 = e189_zhimeng_us11365181_rows.csv (secondary), LOCKED_Hansoh2024 = e190_hansoh_wo2024067819_rows.csv (secondary), LOCKED_Biohaven2023b = e192_biohaven_wo2023164537_rows.csv (secondary), LOCKED_Valeant2008 = e191_valeant_us8293911_rows.csv (secondary), LOCKED_Legacy = e186_legacy_patent_rows.csv (9 compounds, descriptive). Actives = label A rows not already in the pool (InChIKey block 1).
Gate (fixed now), primary family only: BAND CONFIRMED if W < 0.90 (otherwise UNINFORMATIVE, ceiling) AND BAND - W >= +0.02 AND the 95 % lower bound of a paired cluster bootstrap (Butina 0.60 clusters of the family, 5,000 resamples) > 0. Otherwise NOT CONFIRMED. Secondary families: descriptive; a secondary family losing more than 0.05 is reported as a warning.
Predictions: Biohaven W >= 0.90 (ceiling, UNINFORMATIVE) ~40 %; BAND CONFIRMED ~12 %; BAND - W > 0 on Biohaven ~45 %; Zhimeng BAND - W > 0 ~50 %.
Limits: one primary family; the router rule was chosen from E181-E183 results; GF is trained on dev HTS only; matched decoys are library-style (compare only arms, not absolute levels, with E179); cluster bootstrap assumes the cluster-weighted mean is the mean of cluster means.
Usage: python scripts\\e188_band_router_locked.py --workers 8   (and optionally --mode dev)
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
    ap.add_argument("--mode", choices=["locked", "dev"], default="locked")
    ap.add_argument("--force-rescore", action="store_true")
    ap.add_argument("--merge-angelini", action="store_true", default=True)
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
    n_orig = len(pool)
    if a.mode == "locked":
        if (R / "e188_locked_table.csv").exists() and not a.force_rescore:
            raise SystemExit("reports\\e188_locked_table.csv exists: the locked families were already scored once (use --force-rescore only with a logged reason)")
        for nm_, fn_ in LOCKED:
            if not (R / fn_).exists():
                print(f"  locked file missing, skipped: {fn_}")
                continue
            lk_ = pd.read_csv(R / fn_, dtype=str, keep_default_na=False)
            add(nm_, list(lk_.loc[lk_["label"] == "A", "smiles"]), "locked")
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
    dpos = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in dev.loc[y == 1, "smiles_std"]]
    rng = np.random.default_rng(SEED)
    HARD = ["Knopp", "paper_OSTACOLO2020_JMC63_163", "chembl_g0", "chembl_g2", "chembl_g6", "chembl_small", "paper_BOCK2019_CMC14_952", "chembl_g7", "chembl_g3", "Icagen", "chembl_g4"]
    bandf = lambda v: np.where(v >= 0.50, "IN", np.where(v >= 0.35, "BORDER", "OUT"))
    rows = []
    fams = [f_ for f_ in sorted(set(famv[n_orig:] if a.mode == "locked" else famv[:n_orig])) if (not a.only or f_ == a.only)]
    for f_ in fams:
        ids = np.where(famv == f_)[0]
        sims = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in ids])) for i in range(n)])
        idset = set(ids.tolist())
        tr = np.array([i for i in range(n_orig) if i not in idset and sims[i] < 0.70])
        pred = train_one(tr)
        s_pool = pred(Xmls)
        srt = np.sort(s_pool)
        pctw = lambda v: (np.searchsorted(srt, v, "left") + np.searchsorted(srt, v, "right")) / (2.0 * len(srt))
        tfp = dpos + [pfp[j] for j in tr]
        ms_pool = np.array([max(DataStructs.BulkTanimotoSimilarity(fp_, tfp)) for fp_ in mls_fp])
        band_pool = bandf(ms_pool)
        pw_pool = pctw(s_pool)
        w_pos = pctw(pred(Xlit[ids]))
        g_raw = np.asarray(gf([pool[i] for i in ids]), float)
        g_pos = np.where(np.isfinite(g_raw), pctg(g_raw), 0.5)
        ms_pos = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], tfp)) for i in ids])
        band_pos = bandf(ms_pos)
        arm_pool = {"W": pw_pool, "MIX": np.where(band_pool == "OUT", 0.5 * pw_pool + 0.5 * pg_pool, pw_pool),
                    "ROUTE": np.where(band_pool == "OUT", pg_pool, pw_pool), "GF": pg_pool,
                    "BAND": np.where(band_pool == "IN", pw_pool, np.where(band_pool == "BORDER", 0.5 * pw_pool + 0.5 * pg_pool, pg_pool))}
        arm_pos = {"W": w_pos, "MIX": np.where(band_pos == "OUT", 0.5 * w_pos + 0.5 * g_pos, w_pos),
                   "ROUTE": np.where(band_pos == "OUT", g_pos, w_pos), "GF": g_pos,
                   "BAND": np.where(band_pos == "IN", w_pos, np.where(band_pos == "BORDER", 0.5 * w_pos + 0.5 * g_pos, g_pos))}
        own = decoys(ids)
        idk = np.array([j for j in range(len(ids)) if own[j] is not None])
        b0p = float(np.nanmean(shares_of(own, b0s([pool[i] for i in ids]), mls_b)[idk])) if len(idk) else float("nan")
        evalble = len(idk) >= 0.7 * len(ids) and len(idk) > 0 and 0.42 <= b0p <= 0.58
        lab = np.asarray(butina([pool[i] for i in ids], 0.60)[0]) if len(ids) > 1 else np.zeros(1, int)
        r = dict(family=f_, n=len(ids), matched=len(idk), B0_plain=b0p, evaluable=evalble, frac_OUT=float((band_pos == "OUT").mean()))
        for k_ in ("W", "MIX", "ROUTE", "GF", "BAND"):
            r[k_] = cw_mean(shares_of(own, arm_pos[k_], arm_pool[k_]), lab, idk) if len(idk) else float("nan")
        r["diff"] = r["BAND"] - r["W"]
        r["frac_IN"] = float((band_pos == "IN").mean())
        r["frac_BORDER"] = float((band_pos == "BORDER").mean())
        r["mean_maxsim"] = float(ms_pos.mean())
        r["removed_train"] = int(sum(1 for i in range(n_orig) if i not in idset and sims[i] >= 0.70))
        r["BAND_lo"] = r["BAND_hi"] = float("nan")
        if len(idk) > 1:
            dd = (shares_of(own, arm_pos["BAND"], arm_pool["BAND"]) - shares_of(own, arm_pos["W"], arm_pool["W"]))[idk]
            lb = lab[idk]
            cm = np.array([dd[lb == c_].mean() for c_ in np.unique(lb)])
            bs_ = [cm[rng.integers(0, len(cm), len(cm))].mean() for _ in range(a.n_boot)]
            r["BAND_lo"], r["BAND_hi"] = float(np.percentile(bs_, 2.5)), float(np.percentile(bs_, 97.5))
        rows.append(r)
        print(f"  {f_:30s} n={len(ids):3d} evaluable={str(evalble):5s} OUT {r['frac_OUT']:.2f}  W {r['W']:.3f}  GF {r['GF']:.3f}  MIX {r['MIX']:.3f}  ROUTE {r['ROUTE']:.3f}  BAND {r['BAND']:.3f} ({r['diff']:+.3f} [{r['BAND_lo']:+.3f}, {r['BAND_hi']:+.3f}])  IN/BORDER/OUT {r['frac_IN']:.2f}/{r['frac_BORDER']:.2f}/{r['frac_OUT']:.2f}  removed {r['removed_train']}", flush=True)
    T = pd.DataFrame(rows)
    out_ = "e188_locked_table.csv" if a.mode == "locked" else "e188_dev_table.csv"
    T.to_csv(R / out_, index=False)
    if a.mode == "dev":
        E = T[T["evaluable"]]
        d = E["diff"].to_numpy()
        print(f"\nDEV (descriptive; router designed after these results): {len(E)} evaluable families, median BAND-W {np.median(d):+.3f}, mean {d.mean():+.3f}, gains {int((d > 0).sum())}, worst {d.min():+.3f}; median MIX-W {np.median((E['MIX'] - E['W']).to_numpy()):+.3f}")
    else:
        for _, r in T.iterrows():
            tag = "PRIMARY" if r["family"] == "LOCKED_Biohaven2023" else "secondary/descriptive"
            print(f"\n{r['family']} ({tag}): n={int(r['n'])} matched={int(r['matched'])} evaluable={r['evaluable']} W {r['W']:.3f} BAND {r['BAND']:.3f} ({r['diff']:+.3f} [{r['BAND_lo']:+.3f}, {r['BAND_hi']:+.3f}]) GF {r['GF']:.3f}")
            if r["family"] == "LOCKED_Biohaven2023":
                if r["W"] >= 0.90:
                    print("READING (as declared): UNINFORMATIVE (W at ceiling >= 0.90)")
                else:
                    ok = r["diff"] >= 0.02 and r["BAND_lo"] > 0
                    print(f"READING (as declared): {'BAND CONFIRMED' if ok else 'NOT CONFIRMED'}")
            elif r["diff"] < -0.05:
                print("  WARNING: secondary family loses more than 0.05")
        if "LOCKED_Biohaven2023" not in set(T["family"]):
            print("primary locked family missing: no reading")
    print(f"wrote reports\\{out_}")


if __name__ == "__main__":
    main()
