#!/usr/bin/env python
"""
E175 (declared in docs/experiment_log.md BEFORE it is run): PRODUCTION FIT and rescoring of the vendor candidate table; optional ONE-TIME locked-set scoring.
Step 1 (always): read reports\\e169_result.json (written by E169) and use its declared reading: BAGGED W at weight 1.0 -> 8-member stratified bootstrap bag; SINGLE W at weight 1.0; otherwise W at weight 0.3 (single). Training data: ALL dev HTS rows + the 238 potent ChEMBL literature rows + the fresh actives of E166/E171 (58 + Wang 1025c = 59, same E116 patent guard), each with 20 matched MEDCHEM negatives, indicator column, literature weight as read. The model is saved to models\\w_production.joblib (members, recipe, weight, feature names).
Step 2 (always): rescore reports\\phase3_table_new.csv (vendor library, top 2,000 by C2; unseen compounds, so the scores are prospective). Writes reports\\phase3_table_newW.csv: same columns, score_C2 replaced by the W probability (mean member logit through the sigmoid), rank and score_pct recomputed within the table, original values kept as score_C2_orig / rank_C2_orig, plus score_W_sd (spread of member logits; 0 for a single model) and rank_shift. Then run: python scripts\\make_shortlist.py --tag newW (the E30 rule, unchanged, reads phase3_table_newW.csv and writes shortlist_newW.csv). Limits: only the 2,000 compounds already in the table are re-ranked (a W-top compound outside the C2 top 2,000 is missed); the applicability tier, flags and ADMET columns are the frozen ones from the C2 run; the HTS table (phase3_table.csv) is NOT rescored because every HTS compound is a training row (scores would be in-sample).
Step 3 (only with --score-locked; run ONCE): scores the 101 ACTIVE Knopp compounds of reports\\e172_knopp_patent_rows.csv (locked, never trained on). Metric: cw-AUC = per-positive share of 50 property-matched MLSMR decoys scored below, equal weight per Butina 0.60 group (6 groups), cluster bootstrap 5,000; BASE shown as reference. Declared reading (fixed now): TARGET MET if cw-AUC >= 0.90; NEAR if 0.80-0.90; BELOW if < 0.80; the lower bound of the interval is reported and with 6 groups it will be wide; a number >= 0.90 alone does not prove general generalisation (one chemotype family). Predictions: TARGET MET ~15 %, NEAR ~35 %, BELOW ~50 %; cw-AUC 0.65-0.90 ~75 %; production beats BASE on this set ~90 %. The result is reported whatever it is, no refit follows from it, and the script refuses to score the locked set twice (flag file reports\\e175_locked_done.txt).
Usage: python scripts\\e175_production_w.py [--workers 8] [--score-locked]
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

    def train_ch(Xb, yb):
        m = clone(base).fit(Xb, yb)
        return lambda Xm: m.predict_proba(Xm)[:, 1]

    def pct(ref):
        s_ = np.sort(ref)
        return lambda v: (np.searchsorted(s_, v, "left") + np.searchsorted(s_, v, "right")) / (2.0 * len(s_))

    def arm_scores(fn_ch_or_base_h, base_h, ch_h, ch_pool, wch):
        pb, pc = pct(base_pool), pct(ch_pool)
        return (1 - wch) * pb(base_h) + wch * pc(ch_h), (1 - wch) * pb(base_pool) + wch * pc(ch_pool)

    n = len(lit)
    valid = np.zeros(n, bool)
    import joblib
    N_BAG = 8
    lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    rd = json.loads((R / "e169_result.json").read_text())["reading"]
    if "BAGGED" in rd:
        recipe, w_lit = "bag", 1.0
    elif "SINGLE" in rd:
        recipe, w_lit = "single", 1.0
    else:
        recipe, w_lit = "single", 0.3
    print(f"E169 reading: {rd} -> recipe {recipe}, literature weight {w_lit}; literature rows {len(lit)} (of which fresh {n_fresh})")
    n = len(lit)
    Xb, yb = block(np.arange(n), "L2")
    Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
    ya = np.concatenate([y, yb])
    sw = np.r_[np.ones(len(y)), np.full(Xb.shape[0], w_lit)]
    src_ = np.r_[np.zeros(len(y), int), np.ones(Xb.shape[0], int)]
    members = []
    if recipe == "bag":
        strata = [np.where((src_ == s_) & (ya == l_))[0] for s_ in (0, 1) for l_ in (0, 1)]
        for i in range(N_BAG):
            r = np.random.default_rng(SEED + 700 + i)
            bi = np.concatenate([r.choice(ix, len(ix)) for ix in strata if len(ix)])
            members.append(clone(base).fit(Xa[bi], ya[bi], sample_weight=sw[bi]))
            print(f"  fitted member {i + 1} of {N_BAG}", flush=True)
    else:
        members.append(clone(base).fit(Xa, ya, sample_weight=sw))

    def logits(Xm):
        Z = addcol(Xm, np.zeros(Xm.shape[0]))
        return np.vstack([lg_(m.predict_proba(Z)[:, 1]) for m in members])

    def score(Xm):
        return logits(Xm).mean(axis=0)

    (R.parent / "models").mkdir(exist_ok=True)
    joblib.dump(dict(members=members, recipe=recipe, weight=w_lit, reading=rd, n_literature=n, n_fresh=n_fresh), R.parent / "models" / "w_production.joblib")
    print("saved models\\w_production.joblib")

    # ---- step 2: vendor table
    tab_ = pd.read_csv(R / "phase3_table_new.csv")
    Xv = feats(list(tab_["smiles"]))
    lv = logits(Xv)
    out = tab_.copy()
    out["score_C2_orig"] = tab_["score_C2"]
    out["rank_C2_orig"] = tab_["rank"]
    out["score_C2"] = 1 / (1 + np.exp(-lv.mean(axis=0)))
    out["score_W_sd"] = lv.std(axis=0)
    out = out.sort_values("score_C2", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["score_pct"] = 1 - (out["rank"] - 1) / len(out)
    out["rank_shift"] = out["rank_C2_orig"] - out["rank"]
    out.to_csv(R / "phase3_table_newW.csv", index=False)
    from scipy.stats import spearmanr
    rho = spearmanr(out["score_C2_orig"], out["score_C2"])[0]
    t50 = len(set(out.nsmallest(50, "rank")["cid"]) & set(out.nsmallest(50, "rank_C2_orig")["cid"]))
    t100 = len(set(out.nsmallest(100, "rank")["cid"]) & set(out.nsmallest(100, "rank_C2_orig")["cid"]))
    print(f"vendor table rescored: {len(out)} compounds; Spearman(C2, W) {rho:.3f}; top-50 overlap {t50}; top-100 overlap {t100}")
    print("wrote reports\\phase3_table_newW.csv; next: python scripts\\make_shortlist.py --tag newW")

    # ---- step 3: locked set, once
    if a.score_locked:
        flag = R / "e175_locked_done.txt"
        if flag.exists():
            print("locked set already scored once (flag file exists): refusing to score again")
            return
        kn = pd.read_csv(R / "e172_knopp_patent_rows.csv", dtype=str, keep_default_na=False)
        kn = kn[kn["label"] == "A"]
        ks = [Chem.MolToSmiles(standardize(s_)) for s_ in kn["smiles"] if standardize(s_) is not None]
        labk = np.asarray(butina(ks, 0.60)[0])
        zk, bk = sc_all.transform(props(ks)), b0s(ks)
        ownk = []
        for j in range(len(ks)):
            cand = np.where(np.abs(mls_b - bk[j]) <= a.caliper * mls_b.std())[0]
            ownk.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zk[j], axis=1))[:50]])
        okk = np.array([o is not None for o in ownk])
        sk = lambda sc, ps: np.array([share(sc[j], ps[ownk[j]]) if ownk[j] is not None else np.nan for j in range(len(ks))])
        Xk = feats(ks)
        perk = {"BASE": sk(base.predict_proba(Xk)[:, 1], base_pool), "B0": sk(b0s(ks), mls_b), "PROD": sk(score(Xk), score(Xmls))}
        idk = np.where(okk)[0]
        b0k = float(perk["B0"][idk].mean())
        print(f"\nLOCKED SET (Knopp): {len(ks)} actives, {len(np.unique(labk))} groups {sorted(np.bincount(labk).tolist(), reverse=True)}, off-support {len(ks) - len(idk)}, B0 plain {b0k:.3f}")
        rng2 = np.random.default_rng(SEED)
        cwb, cwp = cw_mean(perk["BASE"], labk, idk), cw_mean(perk["PROD"], labk, idk)
        ci = boot(perk["PROD"], labk, idk, a.n_boot, rng2)
        cd = boot(perk["PROD"], labk, idk, a.n_boot, rng2, w=perk["BASE"])
        print(f"cw-AUC  BASE {cwb:.3f}   PRODUCTION {cwp:.3f}  95% cluster-bootstrap [{ci[0]:.3f}, {ci[1]:.3f}]   PROD - BASE {cwp - cwb:+.3f} [{cd[0]:+.3f}, {cd[1]:+.3f}]")
        for g in np.unique(labk):
            ii = idk[labk[idk] == g]
            print(f"  group {g}: n={len(ii)}  BASE {perk['BASE'][ii].mean():.3f}  PROD {perk['PROD'][ii].mean():.3f}")
        reading = "TARGET MET" if cwp >= 0.90 else ("NEAR" if cwp >= 0.80 else "BELOW")
        if not (0.42 <= b0k <= 0.58):
            reading += " (matching check FAILED: inconclusive)"
        print(f"\nREADING (as declared): {reading}")
        flag.write_text(f"scored once: PROD {cwp:.4f} BASE {cwb:.4f} reading {reading}\n")
        pd.DataFrame(dict(smiles=ks, group=labk, BASE=perk["BASE"], PROD=perk["PROD"])).to_csv(R / "e175_locked_rows.csv", index=False)


if __name__ == "__main__":
    main()
