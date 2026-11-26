#!/usr/bin/env python
"""
E185 (declared in docs/experiment_log.md BEFORE it is run; descriptive, no gate): overlap of the extracted paper-table series with the training pool.
For each series of E180 (ARDP2022, CMDC2022, ML213, LIU2019, AMATO2011, MUSELLA2022, BOCK2019, HN37, YANG2018, QI2011, KNOPP; actives with a parsed potency) report: n actives, how many have the same InChIKey block 1 as a compound already in the pool (ChEMBL 238 + 59 fresh + patents; pool family printed), how many are NOT in the pool and their max Tanimoto to the pool (Morgan r2, 2048), median and share >= 0.70.
Writes reports\\e185_series_not_in_pool.csv (series, smiles, potency, max_sim_to_pool, nearest_pool_family) = candidates that could be added to training if a family-level decision is made (they are NOT added by this script).
Reading (descriptive, not a gate): a series is TRAINABLE-NEW if >= 8 actives are not in the pool; PARTLY if 1-7; ALREADY IN POOL if 0. A series whose members were used in earlier tests (E75-E81, E83, E97, E111b) is a WEAK lock: adding it to training costs those tests' independence, so only the pool question is answered here.
Predictions (mine): Greifswald ARDP/CMDC mostly NOT in pool (~85 %); ML213, Liu, Amato, Musella mostly in ChEMBL (~60 %); Qi, Yang, Bock, HN37 in pool by construction (fresh or ChEMBL).
Usage: python scripts\\e185_paper_table_overlap.py --workers 8      (no fits; about a minute)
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

    pk = {}
    for i, s_ in enumerate(pool):
        pk[MolToInchiKey(Chem.MolFromSmiles(s_))[:14]] = i
    out = []
    print(f"\npool {len(pool)} positives; series overlap (InChIKey block 1):")
    print(f"{'series':12s} {'n':>4s} {'in pool':>8s} {'not in pool':>12s} {'median max-sim (not in pool)':>30s} {'share >= 0.70':>14s}  status / pool families of the overlap")
    for nm, d_ in SER.items():
        inn, fams_in, notin = 0, {}, []
        for s_, p_ in zip(d_["smiles"], d_["pot"]):
            k_ = MolToInchiKey(Chem.MolFromSmiles(s_))[:14]
            if k_ in pk:
                inn += 1
                f_ = famv[pk[k_]]
                fams_in[f_] = fams_in.get(f_, 0) + 1
            else:
                fp_ = MG.GetFingerprint(Chem.MolFromSmiles(s_))
                sims = DataStructs.BulkTanimotoSimilarity(fp_, pfp)
                j = int(np.argmax(sims))
                notin.append((s_, float(p_), float(sims[j]), famv[j]))
        ms = [x[2] for x in notin]
        st = "TRAINABLE-NEW" if len(notin) >= 8 else ("PARTLY" if len(notin) >= 1 else "ALREADY IN POOL")
        print(f"{nm:12s} {len(d_['smiles']):4d} {inn:8d} {len(notin):12d} {(np.median(ms) if ms else float('nan')):30.2f} {((np.mean(np.array(ms) >= 0.70)) if ms else float('nan')):14.2f}  {st}; in pool: {fams_in}")
        for s_, p_, m_, f_ in notin:
            out.append(dict(series=nm, smiles=s_, potency=p_, max_sim_to_pool=m_, nearest_pool_family=f_))
    pd.DataFrame(out).to_csv(R / "e185_series_not_in_pool.csv", index=False)
    print(f"\nwrote reports\\e185_series_not_in_pool.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
