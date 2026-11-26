#!/usr/bin/env python
"""
E159 (declared in docs/experiment_log.md BEFORE it is run): do W (BAG8-type base model + literature rows at weight 0.3, the only arm that passed E116) and GF carry complementary information? W adds literature knowledge to the HTS model; GF (CheMeleon-initialised chemprop on the dev HTS) is a different architecture that beat BAG8 on literature chemistry (E139, E157). Untested: a W + GF blend. Same machinery, positives, matched decoys, fold assignments and repeats as E116 (copied setup; no CTRL seeds, no gate (c)).
Arms (per-positive share of its 50 matched MLSMR decoys, cluster-weighted AUC): BASE (HTS-only), W (trained per held-out fold as E116), GF (trained on dev HTS only, no literature rows), WG = 0.5 pct(W) + 0.5 pct(GF) and BG = 0.5 pct(BASE) + 0.5 pct(GF), where pct = percentile within the MLSMR pool (as the E116 blends S25/S50). Pairwise differences with cluster bootstrap (5,000), 5 repeats of the group-fold assignment.
Gate T (transfer, fixed now): COMPLEMENTARY if WG - W >= +0.02 with lower bound > 0 AND WG - GF >= +0.02 with lower bound > 0 AND both differences > 0 in >= 4 of 5 repeats; WORSE if WG < max(W, GF) - 0.02; NO ADDED VALUE otherwise. INCONCLUSIVE if the matching check fails (B0 plain outside [0.42, 0.58]) or > 30 % of positives are off-support. Descriptive: W - GF, BG - BASE, WG - BG with intervals.
Gate L (library chemistry, fixed now): on the structure-key-clean E78 P vs R rows (as E138: rows whose InChIKey block is in dev are dropped), W trained on all dev + all literature rows, scores of BASE, W, GF and the rank-mean blends WG and BG (rank-mean within the evaluated rows, as E138's TOP_MEAN), AUC P vs R with Butina-0.50 cluster bootstrap (1,000). LIBRARY OK if WG - BASE >= -0.01 AND W - BASE >= -0.01 (point estimates; intervals printed); LIBRARY COST otherwise. NOTE: GF has no out-of-fold dev scores, so the dev-HTS gate (c) of E116 cannot be computed for any GF blend; gate L on E78 is the only library check.
Overall reading: W+GF ADOPTION CANDIDATE if T is COMPLEMENTARY and L is LIBRARY OK; KEEP W ALONE otherwise. Nothing is adopted by this script.
Predictions: T COMPLEMENTARY ~30 %, NO ADDED VALUE ~55 %, WORSE ~10 %, INCONCLUSIVE ~5 %; L LIBRARY OK ~65 %; overall W+GF CANDIDATE ~20 %.
Limits: same 238 positives and decoys as E116 (MLSMR decoys, so GF's possible med-chem style advantage is not removed; E158 tests that for CONS); GF was trained without literature rows so WG mixes two different knowledge sources; one set; E78 rows are library compounds scored by a W model that includes literature negatives from the MEDCHEM pool; no HTS gate (c) for GF blends (see above).
Usage: python scripts\\e159_w_gf_combination.py [--workers 8] [--repeats 5] [--n-boot 5000]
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
    ap.add_argument("--repeats", type=int, default=5)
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
    ARMS = [("L2", "L2C"), ("W", "WC"), ("S25", "S25C"), ("S50", "S50C"), ("CH", "CHC")]
    keys = ("BASE", "B0") + tuple(k for p_ in ARMS for k in p_)
    reps = []
    fold0 = fold_of.copy()
    sizes = np.bincount(lab_all)

    # ======================= E159 =======================
    from e133_overlap_audit import key14
    from gf_followup_eval import GF
    gf = GF(R, a.workers)
    g_lit, g_mls = np.asarray(gf(lit), float), np.asarray(gf(mls), float)
    keys = ("BASE", "B0", "W", "GF", "WG", "BG")
    reps = []
    fold0 = fold_of.copy()
    sizes = np.bincount(lab_all)
    for rep in range(a.repeats):
        if rep == 0:
            fold_of = fold0.copy()
        else:
            rg = np.random.default_rng(SEED + 101 * rep)
            order = sorted(range(len(sizes)), key=lambda g: (-sizes[g], rg.random()))
            load = np.zeros(a.folds)
            gfm = {}
            for g in order:
                f_ = int(np.argmin(load + 1e-6 * rg.random(a.folds)))
                gfm[g] = f_
                load[f_] += sizes[g]
            fold_of = np.array([gfm[g] for g in lab_all])
        print(f"\n#### repeat {rep}: fold sizes {[int((fold_of == f_).sum()) for f_ in range(a.folds)]}", flush=True)
        per = {k: np.full(n, np.nan) for k in keys}
        for f_ in range(a.folds):
            held = np.where(fold_of == f_)[0]
            other = np.where(fold_of != f_)[0]
            hsm = [lit[i] for i in held]
            zh, bh = sc_all.transform(props(hsm)), b0s(hsm)
            own = []
            for j in range(len(held)):
                cand = np.where(np.abs(mls_b - bh[j]) <= a.caliper * mls_b.std())[0]
                own.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zh[j], axis=1))[:50]])
            valid[held] = np.array([o is not None for o in own])
            shares = lambda sc, ps, own=own, held=held: np.array([share(sc[j], ps[own[j]]) if own[j] is not None else np.nan for j in range(len(held))])
            Xh = Xlit[held]
            bsh = base.predict_proba(Xh)[:, 1]
            per["BASE"][held] = shares(bsh, base_pool)
            per["B0"][held] = shares(b0s(hsm), mls_b)
            gh = g_lit[held]
            per["GF"][held] = shares(gh, g_mls)
            sim = np.array([max(DataStructs.BulkTanimotoSimilarity(lfp[i], [lfp[j] for j in held])) for i in other])
            k45 = other[sim < TH]
            blk = block(k45, "L2")
            fW = train_w(*blk)
            w_h, w_p = fW(Xh), fW(Xmls)
            per["W"][held] = shares(w_h, w_p)
            pw, pg, pb = pct(w_p), pct(g_mls), pct(base_pool)
            per["WG"][held] = shares(0.5 * pw(w_h) + 0.5 * pg(gh), 0.5 * pw(w_p) + 0.5 * pg(g_mls))
            per["BG"][held] = shares(0.5 * pb(bsh) + 0.5 * pg(gh), 0.5 * pb(base_pool) + 0.5 * pg(g_mls))
            print(f"fold {f_}: held out {len(held)}; external kept {len(k45)} of {len(other)}", flush=True)
        reps.append({k: per[k].copy() for k in keys})
    per = {k: np.nanmean(np.vstack([r_[k] for r_ in reps]), axis=0) for k in keys}
    idx = np.where(valid)[0]
    n_off = int(n - len(idx))
    b0p = float(per["B0"][idx].mean())
    ok = (0.42 <= b0p <= 0.58) and n_off / n <= 0.30
    print(f"\noff-support positives {n_off} of {n}; evaluated {len(idx)} in {len(np.unique(lab_all[idx]))} groups; matching check B0 plain {b0p:.3f}: {'ok' if ok else 'FAILED / INCONCLUSIVE'}")
    cw = {k: cw_mean(per[k], lab_all, idx) for k in keys}
    print("cw-AUC  " + "  ".join(f"{k} {cw[k]:.3f}" for k in keys))
    rng2 = np.random.default_rng(SEED)
    ci, dd = {}, {}
    for nm, (x, y_) in {"WG-W": ("WG", "W"), "WG-GF": ("WG", "GF"), "W-GF": ("W", "GF"), "BG-BASE": ("BG", "BASE"), "WG-BG": ("WG", "BG"), "W-BASE": ("W", "BASE")}.items():
        dd[nm] = cw_mean(per[x] - per[y_], lab_all, idx)
        ci[nm] = boot(per[x], lab_all, idx, a.n_boot, rng2, w=per[y_])
        print(f"  {nm:8s} {dd[nm]:+.3f} [{ci[nm][0]:+.3f}, {ci[nm][1]:+.3f}]")
    c1 = sum(cw_mean(r_["WG"] - r_["W"], lab_all, idx) > 0 for r_ in reps)
    c2 = sum(cw_mean(r_["WG"] - r_["GF"], lab_all, idx) > 0 for r_ in reps)
    cons_ok = c1 >= 0.8 * len(reps) and c2 >= 0.8 * len(reps)
    print(f"consistency: WG > W in {c1}/{len(reps)} repeats, WG > GF in {c2}/{len(reps)}")
    if not ok:
        gate_t = "INCONCLUSIVE"
    elif dd["WG-W"] >= 0.02 and ci["WG-W"][0] > 0 and dd["WG-GF"] >= 0.02 and ci["WG-GF"][0] > 0 and cons_ok:
        gate_t = "COMPLEMENTARY"
    elif cw["WG"] < max(cw["W"], cw["GF"]) - 0.02:
        gate_t = "WORSE"
    else:
        gate_t = "NO ADDED VALUE"
    print(f"GATE T (as declared): {gate_t}")

    # ---------------- gate L: structure-key-clean E78 P vs R
    devkeys = {k for k in (key14(s) for s in dev["smiles_std"].dropna().unique()) if k}
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "R"])].reset_index(drop=True)
    s78 = s78[[key14(x) not in devkeys for x in s78["smi"]]].reset_index(drop=True)
    smi78 = list(s78["smi"])
    y78 = (s78["group"] == "P").to_numpy().astype(int)
    X78 = feats(smi78)
    blkA = block(np.arange(n), "L2")
    fWa = train_w(*blkA)
    sc78 = {"BASE": base.predict_proba(X78)[:, 1], "W": fWa(X78), "GF": np.asarray(gf(smi78), float)}
    rk = lambda v: rankdata(v) / len(v)
    sc78["WG"] = 0.5 * rk(sc78["W"]) + 0.5 * rk(sc78["GF"])
    sc78["BG"] = 0.5 * rk(sc78["BASE"]) + 0.5 * rk(sc78["GF"])
    auc = {k: float(roc_auc_score(y78, v)) for k, v in sc78.items()}
    lab78 = np.asarray(butina(smi78, 0.5)[0])
    ucl78 = np.unique(lab78)
    mem = {c: np.where(lab78 == c)[0] for c in ucl78}
    bs = {nm: [] for nm in ("WG-BASE", "W-BASE", "WG-W")}
    for _ in range(1000):
        ii = np.concatenate([mem[c] for c in rng2.choice(ucl78, len(ucl78), replace=True)])
        if 0 < y78[ii].sum() < len(ii):
            a_ = {k: roc_auc_score(y78[ii], sc78[k][ii]) for k in ("BASE", "W", "WG")}
            bs["WG-BASE"].append(a_["WG"] - a_["BASE"])
            bs["W-BASE"].append(a_["W"] - a_["BASE"])
            bs["WG-W"].append(a_["WG"] - a_["W"])
    print(f"\nE78 clean rows {len(smi78)} (P {int(y78.sum())}, R {int((1 - y78).sum())}), clusters {len(ucl78)}")
    print("AUC P vs R: " + "  ".join(f"{k} {auc[k]:.3f}" for k in sc78))
    for nm, v in bs.items():
        x_, y2 = nm.split("-")
        print(f"  {nm:8s} {auc[x_] - auc[y2]:+.3f} [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]")
    gate_l = "LIBRARY OK" if (auc["WG"] - auc["BASE"] >= -0.01 and auc["W"] - auc["BASE"] >= -0.01) else "LIBRARY COST"
    print(f"GATE L (as declared): {gate_l}")
    overall = "W+GF ADOPTION CANDIDATE" if (gate_t == "COMPLEMENTARY" and gate_l == "LIBRARY OK") else "KEEP W ALONE"
    print(f"\nREADING (as declared): {overall} (T {gate_t}, L {gate_l})")
    (R / "e159_result.json").write_text(json.dumps(dict(reading=overall, gate_t=gate_t, gate_l=gate_l, cw=cw, diffs=dd, ci=ci, auc78=auc), default=float, indent=1))
    pd.DataFrame({"smiles": lit, "group": lab_all, **per}).to_csv(R / "e159_rows.csv", index=False)


if __name__ == "__main__":
    main()
