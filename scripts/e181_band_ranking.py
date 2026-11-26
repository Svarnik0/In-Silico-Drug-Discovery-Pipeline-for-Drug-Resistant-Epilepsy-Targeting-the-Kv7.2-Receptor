#!/usr/bin/env python
"""
E181 (declared in docs/experiment_log.md BEFORE it is run): can the applicability band (IN >= 0.50 / BORDER 0.35-0.50 / OUT < 0.35 max Tanimoto to the training positives) improve RANKING and not only flag? Four arms, tested inside the E179 leave-one-family-out folds (same family definition, same >= 0.70 removal, recipe W weight 1.0 single model).
Per held-out family: the family's positives plus 1,000 random MLSMR decoys (seeded) are scored by the model trained without the family; each row gets pctW (percentile of the W score within the fold's whole MLSMR pool), pctGF (percentile of the GF score, trained on dev HTS only, so no family leakage, within the MLSMR pool), max and top-5 mean Tanimoto to that fold's training positives (dev HTS positives + remaining pool positives) and the band. All folds are pooled into one list (positives ~600, decoys ~15,000).
Arms (fixed now): W = pctW. A1 SHRINK = w_band * pctW + (1 - w_band) * 0.5 with w = 1.0 IN, 0.8 BORDER, 0.4 OUT. A2 CALIBRATE = logistic regression (class-balanced) on logit(pctW), band dummies and their interactions, fitted on the OTHER families' rows and applied to the held-out family (leave-family-out). A3a ROUTE-GF = pctGF for OUT rows, pctW otherwise. A3b ROUTE-MIX = 0.5 pctW + 0.5 pctGF for OUT rows, pctW otherwise. A4 SIM-FEATURE = logistic regression on logit(pctW), max similarity, their product and top-5 mean, leave-family-out. (A2 and A4 calibrators see scores from models that were trained with the held-out family present; this does not touch the held-out labels and is stated as a limit.)
Metric: pooled precision at the top 100 (primary), also top 50, top 200, AUC and EF at 1 %; family-level bootstrap (families resampled with their rows, 2,000), paired difference to W, 99 % interval (5 arms, Bonferroni-type). Gate (fixed now): an arm HELPS if precision@100 minus W >= +0.05 with 99 % lower bound > 0 AND the number of families with at least one positive in the pooled top 200 does not fall by more than 2 relative to W (discovery guard). Reading: BAND RANKING HELPS (arm names) / NO GAIN / HARMS (an arm lowers precision@100 by >= 0.05 with upper bound < 0, descriptive).
Predictions: NO GAIN ~60 %; A2 or A4 helps ~25 %; A3 helps ~12 %; A1 helps ~3 %; A1 and A3a lower the discovery guard count (families recovered) ~70 %.
Limits: decoys are mostly OUT, so band-based re-weighting mostly moves positives of an unseen family DOWN (this is the discovery cost, reported per arm); pooled list mixes models of different folds (percentiles make them comparable but not identical); 15 or so families; decoys are random library compounds, not a vendor list; GF is trained on HTS only, so GF carries no literature knowledge.
Usage: python scripts\\e181_band_ranking.py --workers 8      (--quick = smoke test, not a result; reuses the GF cache reports\\e103_gf_cache.pkl)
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
        add("Angelini_" + str(n_), load_smiles(R / f_), "patent")
    add("Biohaven", bio, "patent")
    kn_ = pd.read_csv(R / "e172_knopp_patent_rows.csv", dtype=str, keep_default_na=False)
    add("Knopp", list(kn_.loc[kn_["label"] == "A", "smiles"]), "patent")
    famv = np.array(famv)
    ctype = np.array(ctype)
    fc = pd.Series(famv).value_counts()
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
    from sklearn.linear_model import LogisticRegression as LR2
    lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    gf = GF(R, a.workers)
    g_mls = np.asarray(gf(mls), float)
    g_sorted = np.sort(g_mls[np.isfinite(g_mls)])
    pctg = lambda v: (np.searchsorted(g_sorted, v, "left") + np.searchsorted(g_sorted, v, "right")) / (2.0 * len(g_sorted))
    dpos = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in dev.loc[y == 1, "smiles_std"]]
    rng = np.random.default_rng(SEED)
    dec_idx = {}
    rows = []
    fams = [f_ for f_ in sorted(set(famv)) if (not a.only or f_ == a.only)]
    for f_ in fams:
        ids = np.where(famv == f_)[0]
        sims = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in ids])) for i in range(n)])
        idset = set(ids.tolist())
        tr = np.array([i for i in range(n) if i not in idset and sims[i] < 0.70])
        pred = train_one(tr)
        s_pool = pred(Xmls)
        srt = np.sort(s_pool)
        pctw = lambda v: (np.searchsorted(srt, v, "left") + np.searchsorted(srt, v, "right")) / (2.0 * len(srt))
        d_ix = rng.choice(len(mls), min(1000, len(mls)), replace=False)
        tfp = dpos + [pfp[j] for j in tr]
        items = [(pool[i], 1, pred(Xlit[[i]])[0], gf([pool[i]])[0]) for i in ids]
        items += [(mls[j], 0, s_pool[j], g_mls[j]) for j in d_ix]
        for smi_, lab_, sw_, sg_ in items:
            sm = np.sort(np.array(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(smi_)), tfp)))[::-1]
            rows.append(dict(family=f_, label=lab_, pctW=float(pctw(sw_)), pctGF=float(pctg(sg_)) if np.isfinite(sg_) else 0.5, maxsim=float(sm[0]), top5=float(sm[:5].mean())))
        print(f"  fold {f_:20s} positives {len(ids):3d}  training positives {len(tr) + len(dpos)}", flush=True)
    D = pd.DataFrame(rows)
    D["band"] = np.where(D["maxsim"] >= 0.50, "IN", np.where(D["maxsim"] >= 0.35, "BORDER", "OUT"))
    D.to_csv(R / "e181_fold_rows.csv", index=False)
    print("band of positives / decoys: " + ", ".join(f"{b} {int(((D['band'] == b) & (D['label'] == 1)).sum())}/{int(((D['band'] == b) & (D['label'] == 0)).sum())}" for b in ("IN", "BORDER", "OUT")))

    # ---- arms
    D["lw"] = lg_(D["pctW"].clip(0.001, 0.999))
    D["A_W"] = D["pctW"]
    wb = D["band"].map({"IN": 1.0, "BORDER": 0.8, "OUT": 0.4})
    D["A1"] = wb * D["pctW"] + (1 - wb) * 0.5
    D["A3a"] = np.where(D["band"] == "OUT", D["pctGF"], D["pctW"])
    D["A3b"] = np.where(D["band"] == "OUT", 0.5 * D["pctW"] + 0.5 * D["pctGF"], D["pctW"])
    D["bB"] = (D["band"] == "BORDER").astype(float)
    D["bO"] = (D["band"] == "OUT").astype(float)
    X2 = np.c_[D["lw"], D["bB"], D["bO"], D["lw"] * D["bB"], D["lw"] * D["bO"]]
    X4 = np.c_[D["lw"], D["maxsim"], D["lw"] * D["maxsim"], D["top5"]]
    D["A2"] = np.nan
    D["A4"] = np.nan
    for f_ in fams:
        te = (D["family"] == f_).to_numpy()
        for nm_, XX in (("A2", X2), ("A4", X4)):
            m_ = LR2(max_iter=2000, class_weight="balanced").fit(XX[~te], D.loc[~te, "label"])
            D.loc[te, nm_] = m_.decision_function(XX[te])
    ARMS = ["A_W", "A1", "A2", "A3a", "A3b", "A4"]
    labs = D["label"].to_numpy()
    fam_arr = D["family"].to_numpy()

    def metrics(idx, arm):
        sc = D[arm].to_numpy()[idx]
        lb = labs[idx]
        order = np.argsort(-sc, kind="stable")
        out = {}
        for k_ in (50, 100, 200):
            out[f"p{k_}"] = float(lb[order[:k_]].mean())
        out["auc"] = float(roc_auc_score(lb, sc)) if 0 < lb.sum() < len(lb) else np.nan
        k1 = max(1, int(0.01 * len(lb)))
        out["ef1"] = float(lb[order[:k1]].mean() / max(lb.mean(), 1e-9))
        top = order[:200]
        out["fam200"] = len(set(fam_arr[idx][top][lb[top] == 1]))
        return out

    allidx = np.arange(len(D))
    M = {arm: metrics(allidx, arm) for arm in ARMS}
    print("\npooled list: " + f"{int(labs.sum())} positives, {int((1 - labs).sum())} decoys, {len(fams)} families")
    print(f"{'arm':6s} {'p@50':>6s} {'p@100':>6s} {'p@200':>6s} {'AUC':>6s} {'EF1%':>6s} {'families in top200':>20s}")
    for arm in ARMS:
        m = M[arm]
        print(f"{arm:6s} {m['p50']:6.3f} {m['p100']:6.3f} {m['p200']:6.3f} {m['auc']:6.3f} {m['ef1']:6.2f} {m['fam200']:20d}")
    fidx = {f_: np.where(fam_arr == f_)[0] for f_ in fams}
    diffs = {arm: [] for arm in ARMS[1:]}
    for _ in range(2000):
        pick = rng.choice(len(fams), len(fams))
        ii = np.concatenate([fidx[fams[j]] for j in pick])
        mw = metrics(ii, "A_W")["p100"]
        for arm in ARMS[1:]:
            diffs[arm].append(metrics(ii, arm)["p100"] - mw)
    helps = []
    print("\nprecision@100 minus W, 99% family-bootstrap interval, discovery guard (families in top 200 vs W):")
    for arm in ARMS[1:]:
        d0 = M[arm]["p100"] - M["A_W"]["p100"]
        lo, hi = np.percentile(diffs[arm], [0.5, 99.5])
        guard = M[arm]["fam200"] >= M["A_W"]["fam200"] - 2
        ok = d0 >= 0.05 and lo > 0 and guard
        print(f"  {arm:4s} {d0:+.3f} [{lo:+.3f}, {hi:+.3f}]  families {M[arm]['fam200']} vs {M['A_W']['fam200']}  guard {'ok' if guard else 'FAIL'}  {'HELPS' if ok else ''}{' HARMS(desc)' if (d0 <= -0.05 and hi < 0) else ''}")
        if ok:
            helps.append(arm)
    print(f"\nREADING (as declared): {'BAND RANKING HELPS (' + ', '.join(helps) + ')' if helps else 'NO GAIN'}")
    print("wrote reports\\e181_fold_rows.csv")


if __name__ == "__main__":
    main()
