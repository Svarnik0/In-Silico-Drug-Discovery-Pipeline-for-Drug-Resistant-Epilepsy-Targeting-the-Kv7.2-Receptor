#!/usr/bin/env python
"""
E180 (declared in docs/experiment_log.md BEFORE it is run): within-series ranking once the site is known.
Series (actives with a numeric potency, >= 8 per series; potency oriented so that larger = more potent): ARDP2022 (T1), CMDC2022 (T1), ML213 (T1+T2, nM), LIU2019, AMATO2011 (T2), MUSELLA2022 (slope at 10 uM), BOCK2019, HN37 (dV1/2), YANG2018, QI2011, KNOPP (ordinal +/++/+++ at 3 uM, many ties). Not used: Hernandez (6 actives), OMEGA (2), Zhang 2025 (7), Ostacolo (value format ambiguous). ARDP/CMDC/OMEGA numbers are ASSUMED to be EC50 in uM (value printed without unit): unverified.
Site labels (from the table SITE_TABLE in this script; status written beside each; NONE is verified by mutagenesis for these series): pore = LIU2019, MUSELLA2022, BOCK2019, HN37, ML213 (retigabine analogues / W236-dependent by recall); vsd = AMATO2011 (ICA-27243 analogues, structural inference); unknown = ARDP2022, CMDC2022, YANG2018, QI2011, KNOPP.
Per series S: W (recipe W, weight 1.0, single model) is trained WITHOUT S (all pool positives of S and every training positive >= 0.70 Tanimoto to a member of S removed), members scored by logit. Arms (within-series Spearman between score and potency, equal weight per series): W; LOCAL(k) for k = 2, 4, 8 = z(W) + z(read-across from k randomly revealed members of the same series; 20 draws), read-across = similarity^3 weighted mean potency; SITE = z(W) + z(read-across from ALL members of other series with the same site label, potency z-scored within its series); controls (descriptive): SITE_ALL (read-across from all other series, site ignored), SITE_SHUF (site labels permuted among labelled series, mean of 50 permutations). A series without a same-site partner has SITE = W.
Gates (fixed now), on the series that have a same-site partner (series-level bootstrap, 5,000): SITE minus W >= +0.10 with lower bound > 0, AND SITE minus LOCAL(4) >= +0.03 (point). Reading: SITE HELPS if both; NO GAIN if not; CANNOT BE RESOLVED if fewer than 5 series have a same-site partner. Descriptive: LOCAL(k) minus W on all series, SITE minus SITE_ALL, SITE minus SITE_SHUF, per-series table.
Predictions: NO GAIN ~65 %, CANNOT BE RESOLVED ~25 %, SITE HELPS ~10 %. With only 5 series (all pore) a lower bound above 0 is unlikely even for a real gain.
Limits: about 11 series; potency from different assays and labs (z-scored within series for read-across); site labels are inference or recall; the model is a classifier, its logit is not a potency; series members are close analogues; Knopp ordinal data are consumed for classification (E175) but not for ordering.
Usage: python scripts\\e180_within_series_site.py --workers 8      (--quick = smoke test, not a result)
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

    import re as _re
    from scipy.stats import spearmanr

    def rd(f_):
        return pd.read_csv(R / f_, dtype=str, keep_default_na=False)

    def num_unit(t):
        m = _re.search(r"(\d+(?:\.\d+)?)\s*(nM|uM)", t)
        if m:
            v_ = float(m.group(1))
            return v_ / 1000.0 if m.group(2) == "nM" else v_
        m = _re.match(r"\s*(\d+(?:\.\d+)?)", t)
        return float(m.group(1)) if m else None

    def p_ec50(t):
        v_ = num_unit(t)
        return -np.log10(v_) if v_ else None

    def p_dv(t):
        m = _re.search(r"dV[\d/]*\s*(-?\d+\.?\d*)\s*mV", t)
        return -float(m.group(1)) if m else None

    def p_slope(t):
        m = _re.search(r"slope\s*(-?\d+\.?\d*)", t)
        return float(m.group(1)) if m else None

    def p_ord(t):
        m = _re.search(r"activity\s*(\++)\s", t)
        return float(len(m.group(1))) if m else None

    # name, file, source filter, potency parser, site, status
    SITE_TABLE = [
        ("ARDP2022", "e75_compounds.csv", ["ARDP2022_T1"], p_ec50, "unknown", "no site label"),
        ("CMDC2022", "e75_compounds.csv", ["CMDC2022_T1"], p_ec50, "unknown", "no site label"),
        ("ML213", "e75b_ml213_compounds.csv", None, p_ec50, "pore", "W236-dependent by recall, UNVERIFIED here"),
        ("LIU2019", "e77a_liu_compounds.csv", None, p_ec50, "pore", "retigabine analogues, structural inference"),
        ("AMATO2011", "e77b_amato_compounds.csv", ["AMATO2011_T2"], p_ec50, "vsd", "ICA-27243 analogues, structural inference"),
        ("MUSELLA2022", "e81_musella_compounds.csv", None, p_slope, "pore", "retigabine analogues, structural inference"),
        ("BOCK2019", "e167_new_paper_compounds_2.csv", ["BOCK2019_CMC14_952"], p_ec50, "pore", "retigabine pyridine analogues, structural inference"),
        ("HN37", "e167_new_paper_compounds_2.csv", ["HN37_JMC64_5816"], p_dv, "pore", "retigabine-type, recall of the 2023 structure paper, UNVERIFIED here"),
        ("YANG2018", "e167_new_paper_compounds_2.csv", ["YANG2018_BMCL28_3004"], p_ec50, "unknown", "no site label"),
        ("QI2011", "e166_new_paper_compounds.csv", ["QI2011_EJMC46_934"], p_ec50, "unknown", "no site label"),
        ("KNOPP", "e172_knopp_patent_rows.csv", None, p_ord, "unknown", "BHV-7000 W236 link UNVERIFIED"),
    ]
    SER = {}
    for nm, fn, srcs, pf, site, stt in SITE_TABLE:
        d_ = rd(fn)
        d_ = d_[d_["label"] == "A"]
        if srcs:
            d_ = d_[d_["source"].isin(srcs)]
        smis, pots, seenk = [], [], set()
        for s_, v_ in zip(d_["smiles"], d_["value_printed"]):
            m_ = standardize(s_)
            p_ = pf(v_)
            if m_ is None or p_ is None or not np.isfinite(p_):
                continue
            k_ = MolToInchiKey(m_)[:14]
            if k_ in seenk:
                continue
            seenk.add(k_)
            smis.append(Chem.MolToSmiles(m_))
            pots.append(float(p_))
        if len(smis) >= a.min_pos:
            SER[nm] = dict(smiles=smis, pot=np.array(pots), site=site, status=stt, keys=seenk)
            print(f"  series {nm}: {len(smis)} actives with a parsed potency, site {site}")
        else:
            print(f"  series {nm}: {len(smis)} actives (< {a.min_pos}): not used")
    for nm, d_ in SER.items():
        d_["fp"] = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in d_["smiles"]]
        d_["z"] = (d_["pot"] - d_["pot"].mean()) / (d_["pot"].std() if d_["pot"].std() > 0 else 1.0)

    lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    zs = lambda v: (v - v.mean()) / (v.std() if v.std() > 0 else 1.0)

    def ra(fps_t, ref_fps, ref_val):
        out = []
        for f_ in fps_t:
            w_ = np.array(DataStructs.BulkTanimotoSimilarity(f_, ref_fps)) ** 3
            out.append(float((w_ * ref_val).sum() / max(w_.sum(), 1e-9)))
        return np.array(out)

    def site_ra(nm, fps_t, labels):
        refs = [m for m in SER if m != nm and labels[m] == labels[nm] and labels[nm] != "unknown"]
        if not refs:
            return None
        rf = [f_ for m in refs for f_ in SER[m]["fp"]]
        rv = np.concatenate([SER[m]["z"] for m in refs])
        return ra(fps_t, rf, rv)

    def all_ra(nm, fps_t):
        refs = [m for m in SER if m != nm]
        rf = [f_ for m in refs for f_ in SER[m]["fp"]]
        rv = np.concatenate([SER[m]["z"] for m in refs])
        return ra(fps_t, rf, rv)

    site0 = {m: SER[m]["site"] for m in SER}
    rng = np.random.default_rng(SEED)
    rows = []
    for nm, d_ in SER.items():
        if a.only and nm != a.only:
            continue
        mk = d_["keys"]
        tr = []
        for i in range(n):
            if MolToInchiKey(Chem.MolFromSmiles(pool[i]))[:14] in mk:
                continue
            if max(DataStructs.BulkTanimotoSimilarity(pfp[i], d_["fp"])) >= 0.70:
                continue
            tr.append(i)
        pred = train_one(np.array(tr))
        w_ = lg_(pred(feats(d_["smiles"])))
        pot = d_["pot"]
        sp_ = lambda sc: float(spearmanr(sc, pot)[0])
        r = dict(series=nm, n=len(pot), site=d_["site"], n_train=len(tr), W=sp_(w_))
        for k_ in (2, 4, 8):
            if len(pot) - k_ < 5:
                r[f"LOCAL{k_}"] = np.nan
                continue
            vals = []
            for _ in range(20):
                rev = rng.choice(len(pot), k_, replace=False)
                te = np.setdiff1d(np.arange(len(pot)), rev)
                rav = ra([d_["fp"][j] for j in te], [d_["fp"][j] for j in rev], pot[rev])
                vals.append(spearmanr(zs(w_[te]) + zs(rav), pot[te])[0])
            r[f"LOCAL{k_}"] = float(np.nanmean(vals))
        sr = site_ra(nm, d_["fp"], site0)
        r["partner"] = sr is not None
        r["SITE"] = sp_(zs(w_) + zs(sr)) if sr is not None else r["W"]
        r["SITE_ALL"] = sp_(zs(w_) + zs(all_ra(nm, d_["fp"])))
        lab_names = [m for m in SER if site0[m] != "unknown"]
        shuf = []
        for _ in range(50):
            perm = dict(site0)
            vals_ = [site0[m] for m in lab_names]
            rng.shuffle(vals_)
            perm.update(dict(zip(lab_names, vals_)))
            sr_ = site_ra(nm, d_["fp"], perm)
            shuf.append(sp_(zs(w_) + zs(sr_)) if sr_ is not None else r["W"])
        r["SITE_SHUF"] = float(np.mean(shuf))
        rows.append(r)
        print(f"  {nm:12s} n={r['n']:3d} site={r['site']:7s} partner={str(r['partner']):5s} W {r['W']:+.3f}  LOCAL2 {r['LOCAL2']:+.3f}  LOCAL4 {r['LOCAL4']:+.3f}  LOCAL8 {r['LOCAL8']:+.3f}  SITE {r['SITE']:+.3f}  SITE_ALL {r['SITE_ALL']:+.3f}  SITE_SHUF {r['SITE_SHUF']:+.3f}", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(R / "e180_series_table.csv", index=False)
    Tp = T[T["partner"]]
    print(f"\nseries with a same-site partner: {len(Tp)} ({', '.join(Tp['series'])})")

    def bdiff(x, y_, nb=5000):
        d = (x - y_).to_numpy()
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(nb)]
        return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    print("descriptive, all series (equal weight): " + "  ".join(f"{c} {T[c].mean():+.3f}" for c in ("W", "LOCAL2", "LOCAL4", "LOCAL8", "SITE", "SITE_ALL", "SITE_SHUF")))
    for k_ in ("LOCAL2", "LOCAL4", "LOCAL8"):
        q = T.dropna(subset=[k_])
        m_, lo_, hi_ = bdiff(q[k_], q["W"])
        print(f"  {k_} - W over {len(q)} series: {m_:+.3f} [{lo_:+.3f}, {hi_:+.3f}]")
    if len(Tp) >= 5:
        m1, l1, h1 = bdiff(Tp["SITE"], Tp["W"])
        m2 = float((Tp["SITE"] - Tp["LOCAL4"]).mean())
        m3 = bdiff(Tp["SITE"], Tp["SITE_ALL"])
        m4 = bdiff(Tp["SITE"], Tp["SITE_SHUF"])
        print(f"\nGATE series ({len(Tp)}): SITE - W {m1:+.3f} [{l1:+.3f}, {h1:+.3f}] (needs >= +0.10, lower > 0); SITE - LOCAL4 {m2:+.3f} (needs >= +0.03)")
        print(f"descriptive: SITE - SITE_ALL {m3[0]:+.3f} [{m3[1]:+.3f}, {m3[2]:+.3f}]; SITE - SITE_SHUF {m4[0]:+.3f} [{m4[1]:+.3f}, {m4[2]:+.3f}]")
        reading = "SITE HELPS" if (m1 >= 0.10 and l1 > 0 and m2 >= 0.03) else "NO GAIN"
    else:
        reading = "CANNOT BE RESOLVED (fewer than 5 series with a same-site partner)"
    print(f"\nREADING (as declared): {reading}")


if __name__ == "__main__":
    main()
