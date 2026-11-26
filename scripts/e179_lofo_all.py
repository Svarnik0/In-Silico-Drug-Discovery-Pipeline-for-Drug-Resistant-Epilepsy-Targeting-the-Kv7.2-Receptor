#!/usr/bin/env python
"""
E179 (declared in docs/experiment_log.md BEFORE it is run): multiple evaluation procedures on ALL available positives: layer A grouped 60/40 split, layer B leave-one-family-out (LOFO). Layer C (new locked family / prospective CRO) is not run here.
Pool: dev HTS (always in training, 36,426 rows, 476 positives) + every literature/patent positive: 238 ChEMBL potent (E116 guard NOT applied here; replaced by the per-fold >= 0.70 removal below), 59 fresh paper actives, Icagen (E54 passed sources), Angelini files (one family each), Biohaven (<= 1 uM novel), Knopp (101 A). Each pool positive gets 20 property-matched MEDCHEM negatives when it is in training (recipe W, weight 1.0, indicator column; single model, not the bag).
Families (fixed here, before any output): Icagen; each Angelini file; Biohaven; Knopp; each fresh paper source; ChEMBL by Butina 0.60 group (groups with >= 8 positives are their own family, the rest = chembl_small); any family below --min-pos (8) positives is pooled into SMALL_POOLED. Company/paper-level families are stricter than chemotype-level ones; reported as such.
Layer B: for each family F: train on dev HTS + all pool positives not in F, after removing every training positive with Tanimoto >= 0.70 to any member of F; score F against 50 property-matched MLSMR decoys per positive (share below; cw-AUC, Butina 0.60 clusters inside F, 2,000 cluster bootstrap). A family is EVALUABLE if >= 50 decoys exist within the caliper for >= 70 % of its positives and plain B0 is in 0.42-0.58; non-evaluable families are listed but not counted. BASE (HTS-only C2) is scored on the same positives. Per-family max similarity to the remaining training positives is printed (descriptive).
Headline (declared): over evaluable families: median cw-AUC, mean, minimum, share of families >= 0.65 and >= 0.70, median W-BASE difference with a family-level bootstrap. PASS if median >= 0.70 AND >= 60 % of families >= 0.65; PARTIAL if median 0.60-0.70; FAIL if median < 0.60. LITERATURE ADDS if median (W - BASE) >= +0.03 with bootstrap lower bound > 0. Predictions: FAIL ~45 %, PARTIAL ~35 %, PASS < 25 %; median about 0.62; LITERATURE ADDS ~55 %. Knopp is a repeat (already scored by E175; production then trained on it NOT; here it is held out): reported, flagged REPEAT, and counted.
Layer A: pooled positives grouped by Butina 0.60, groups shuffled and assigned to train/test splits of 60/40, 70/30 and 80/20 (--ratios, 5 repeats each, seeds SEED+r; amended 2026-11-22 from 60/40 only); training positives >= 0.70 to any test positive removed; reported as mean cw-AUC of W and BASE over repeats. INFLATION EXPECTED (family members split across sides); it is a regression check, not evidence of generalization.
No hyper-parameter or weight is tuned here (frozen: weight 1.0, parameters of reports\\hts_final_candidate.json). Limits: labels mix HTS-style and patch-clamp/patent labels (families reported by type); 8-15 families give wide intervals; decoys are library-style different from literature (E57) so absolute AUC is optimistic and the W-BASE difference is the cleaner quantity; the single W is used, not the bag.
Usage: python scripts\\e179_lofo_all.py --workers 8     (add --only Knopp to run one family; --quick = smoke test, not a result)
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
    ap.add_argument("--ratios", default="0.6,0.7,0.8")
    ap.add_argument("--only", default="")
    ap.add_argument("--merge-angelini", action="store_true")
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

    def decoys(ids):
        zk, bk = sc_all.transform(props([pool[i] for i in ids])), b0s([pool[i] for i in ids])
        own = []
        for j in range(len(ids)):
            cand = np.where(np.abs(mls_b - bk[j]) <= a.caliper * mls_b.std())[0]
            own.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zk[j], axis=1))[:50]])
        return own

    def shares_of(own, sc, ps):
        return np.array([share(sc[j], ps[own[j]]) if own[j] is not None else np.nan for j in range(len(own))])

    def evaluate(ids, tag):
        """train without ids' near neighbours, score ids; returns dict"""
        ids = np.asarray(ids)
        sims = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in ids])) for i in range(n)])
        train_idx = np.array([i for i in range(n) if i not in set(ids.tolist()) and sims[i] < 0.70])
        removed = n - len(ids) - len(train_idx)
        pred = train_one(train_idx)
        own = decoys(ids)
        ok = np.array([o is not None for o in own])
        Xh = Xlit[ids]
        w_ = shares_of(own, pred(Xh), pred(Xmls))
        b_ = shares_of(own, base.predict_proba(Xh)[:, 1], base_pool)
        o_ = shares_of(own, b0s([pool[i] for i in ids]), mls_b)
        lab = np.asarray(butina([pool[i] for i in ids], 0.60)[0]) if len(ids) > 1 else np.zeros(1, int)
        mx = max(max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in train_idx])) for i in ids) if len(train_idx) else 0.0
        mean_max = float(np.mean([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in train_idx])) for i in ids]))
        return dict(ids=ids, W=w_, BASE=b_, B0=o_, lab=lab, ok=ok, removed=removed, n_train=len(train_idx), mean_max_sim=mean_max, max_sim=mx)

    rng = np.random.default_rng(SEED)
    out_rows, summ = [], []
    if "B" in a.layers:
        print("\n=== LAYER B: leave-one-family-out ===")
        for f_ in sorted(set(famv)):
            if a.only and f_ != a.only:
                continue
            ids = np.where(famv == f_)[0]
            r_ = evaluate(ids, f_)
            idk = np.where(r_["ok"])[0]
            evalble = (len(idk) >= 0.7 * len(ids)) and len(idk) > 0
            b0p = float(np.nanmean(r_["B0"][idk])) if len(idk) else float("nan")
            evalble = evalble and 0.42 <= b0p <= 0.58
            cw_w, cw_b = cw_mean(r_["W"], r_["lab"], idk), cw_mean(r_["BASE"], r_["lab"], idk)
            ci = boot(r_["W"], r_["lab"], idk, 2000, rng)
            summ.append(dict(family=f_, type=ctype[ids[0]], n=len(ids), n_matched=len(idk), B0_plain=b0p, evaluable=evalble, W=cw_w, BASE=cw_b, diff=cw_w - cw_b, lo=ci[0], hi=ci[1], removed=r_["removed"], mean_max_sim=r_["mean_max_sim"]))
            for j, i in enumerate(ids):
                out_rows.append(dict(layer="B", family=f_, smiles=pool[i], W=r_["W"][j], BASE=r_["BASE"][j], group=int(r_["lab"][j])))
            print(f"  {f_:22s} n={len(ids):3d} matched={len(idk):3d} B0={b0p:.3f} {'EVAL' if evalble else 'not-evaluable':13s} W {cw_w:.3f} [{ci[0]:.3f},{ci[1]:.3f}]  BASE {cw_b:.3f}  W-BASE {cw_w - cw_b:+.3f}  removed>=0.70 {r_['removed']}  mean max-sim to training positives {r_['mean_max_sim']:.2f}", flush=True)
        S = pd.DataFrame(summ)
        E = S[S["evaluable"]]
        if len(E) >= 3:
            q_med, q_mean, q_min = E["W"].median(), E["W"].mean(), E["W"].min()
            f65, f70 = float((E["W"] >= 0.65).mean()), float((E["W"] >= 0.70).mean())
            bs = [np.median(E["diff"].to_numpy()[rng.integers(0, len(E), len(E))]) for _ in range(5000)]
            mb = [np.median(E["W"].to_numpy()[rng.integers(0, len(E), len(E))]) for _ in range(5000)]
            dlo = float(np.percentile(bs, 2.5))
            print(f"\nLAYER B headline over {len(E)} evaluable families: median {q_med:.3f} [{np.percentile(mb, 2.5):.3f}, {np.percentile(mb, 97.5):.3f}]  mean {q_mean:.3f}  min {q_min:.3f}  share>=0.65 {f65:.2f}  share>=0.70 {f70:.2f}")
            print(f"median W-BASE {E['diff'].median():+.3f}  family-bootstrap lower bound {dlo:+.3f}")
            for t_ in sorted(E["type"].unique()):
                q = E[E["type"] == t_]
                print(f"  type {t_:8s}: {len(q)} families, median W {q['W'].median():.3f}, median W-BASE {q['diff'].median():+.3f}")
            rd = "PASS" if (q_med >= 0.70 and f65 >= 0.60) else ("PARTIAL" if q_med >= 0.60 else "FAIL")
            ad = "LITERATURE ADDS" if (E["diff"].median() >= 0.03 and dlo > 0) else "LITERATURE ADD NOT SHOWN"
            print(f"READING (as declared): LOFO {rd}; {ad}")
        else:
            print("fewer than 3 evaluable families: no reading")
        S.to_csv(R / "e179_lofo_summary.csv", index=False)

    if "A" in a.layers:
        ratios = [float(x_) for x_ in a.ratios.split(",")]
        print(f"\n=== LAYER A: grouped train/test splits of the pooled positives, ratios {', '.join(f'{int(r_ * 100)}/{int(round((1 - r_) * 100))}' for r_ in ratios)} (inflation expected) ===")
        labp = np.asarray(butina(pool, 0.60)[0])
        summ_a = []
        for ratio in ratios:
            res = []
            for rep in range(a.a_repeats):
                r2 = np.random.default_rng(SEED + rep)
                gs = r2.permutation(np.unique(labp))
                tr_g, acc = [], 0
                for g in gs:
                    if acc < ratio * n:
                        tr_g.append(g)
                        acc += int((labp == g).sum())
                tr = np.where(np.isin(labp, tr_g))[0]
                te = np.where(~np.isin(labp, tr_g))[0]
                sims = np.array([max(DataStructs.BulkTanimotoSimilarity(pfp[i], [pfp[j] for j in te])) for i in tr])
                tr = tr[sims < 0.70]
                pred = train_one(tr)
                own = decoys(te)
                idk = np.array([j for j in range(len(te)) if own[j] is not None])
                w_ = shares_of(own, pred(Xlit[te]), pred(Xmls))
                b_ = shares_of(own, base.predict_proba(Xlit[te])[:, 1], base_pool)
                lab = labp[te]
                cw_w, cw_b = cw_mean(w_, lab, idk), cw_mean(b_, lab, idk)
                res.append((cw_w, cw_b))
                print(f"  {int(ratio * 100)}/{int(round((1 - ratio) * 100))} repeat {rep}: train {len(tr)} test {len(te)} (actual test share {len(te) / n:.2f}, matched {len(idk)})  W {cw_w:.3f}  BASE {cw_b:.3f}  W-BASE {cw_w - cw_b:+.3f}", flush=True)
                for j, i in enumerate(te):
                    out_rows.append(dict(layer=f"A{int(ratio * 100)}_{rep}", family=famv[i], smiles=pool[i], W=w_[j], BASE=b_[j], group=int(lab[j])))
            ra = np.array(res)
            summ_a.append((ratio, ra[:, 0].mean(), ra[:, 1].mean(), ra[:, 0].std(), len(ra)))
            print(f"  LAYER A {int(ratio * 100)}/{int(round((1 - ratio) * 100))}: mean over {len(ra)} repeats W {ra[:, 0].mean():.3f} (SD {ra[:, 0].std():.3f})  BASE {ra[:, 1].mean():.3f}", flush=True)
        print("\nLAYER A summary (descriptive; not a generalization claim):")
        for ratio, mw_, mb_, sd_, k_ in summ_a:
            print(f"  {int(ratio * 100)}/{int(round((1 - ratio) * 100))}: W {mw_:.3f} (SD {sd_:.3f})  BASE {mb_:.3f}  W-BASE {mw_ - mb_:+.3f}  ({k_} repeats)")
    outname = "e179_layerA_rows.csv" if a.layers == "A" else "e179_lofo_rows.csv"
    pd.DataFrame(out_rows).to_csv(R / outname, index=False)
    print(f"wrote reports\\{outname}" + ("" if a.layers == "A" else " and reports\\e179_lofo_summary.csv"))


if __name__ == "__main__":
    main()
