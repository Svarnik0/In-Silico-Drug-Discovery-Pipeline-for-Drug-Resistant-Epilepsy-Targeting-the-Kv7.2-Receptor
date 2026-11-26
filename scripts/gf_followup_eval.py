#!/usr/bin/env python
"""
E103: is the GF result of E69 (C2 + chemprop initialised from CheMeleon, EN_GF) robust and useful on the screen side? Declared in docs/experiment_log.md BEFORE it is run. Angelini is NOT used (the EN_GF confirmation is spent). The GF network is the one trained in E69 (reports/e69_work/GF_full_model, 15,476 dev compounds); nothing is retrained except the standing C2 / BAG8 / B0 / NN (build_scorer, as in E97/E100). GF logits are predicted with the chemprop command line and cached (reports/e103_gf_cache.pkl).
  Part A  Icagen vs MLSMR decoys (E62 protocol): GF and EN_GF against C2 and against BAG8 (the better control of E69b); matching check B0 plain <= 0.58.
  Part B  style check as in E69b: AUC of the GF score for MEDCHEM-pool vs MLSMR compounds, and Icagen vs MEDCHEM decoys (M2).
  Part C  screen side (non-dev): E78 P / H_art / R (AUC P vs R, P vs H_art; top-50 artefact share as E100); within-series AUC on the E86 screen series; potency (Spearman, 12 E87 groups + 3 gated panels; descriptive).
EN_GF = (z(C2) + z(GF)) / 2, z over the MLSMR decoy pool (as E69).
Usage: python scripts/gf_followup_eval.py [--workers 8] [--n-boot 3000] [--per-pos 50]   (several minutes to an hour: chemprop predicts about 60-80k molecules once)
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from analog_ranking_suite import MIN_GROUP, MIN_GROUPS, MIN_RANGE, build_scorer, std_smiles
from artefact_rules_eval import butina_labels
from chembl_variant_eval import FILES, build_decoys, load_smiles
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import PASSED, boot, col, cw_mean
from potency_graded_eval import load_screen, parse_potency
from potency_replication_eval import PANELS, add_labels, load_all, spear
from pretrained_views_eval import Gnn, helptext
from screen_series_eval import MIN_A, MIN_I, MIN_SERIES, build_series
from style_matched_eval import build_decoys_m2
from transfer_chembl_test import SEED

RDLogger.DisableLog("rdApp.*")
MG = G.GetMorganGenerator(radius=2, fpSize=2048)
BASELINE_B0 = 0.58


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def share_top(art, score, k):
    k = int(max(1, min(k, len(art))))
    return float(art[np.argsort(-score, kind="stable")[:k]].mean())


class GF:
    def __init__(self, R, workers):
        self.R = R
        self.g = Gnn("GF", True, R / "e69_work", 40, workers)
        self.g.model_dir = R / "e69_work" / "GF_full_model"
        if not self.g.model_dir.exists():
            raise SystemExit(f"{self.g.model_dir} not found: the GF model of E69 is needed (stop)")
        self.g.ph = helptext("predict")
        self.path = R / "e103_gf_cache.pkl"
        self.cache = pickle.load(open(self.path, "rb")) if self.path.exists() else {}

    def __call__(self, smiles):
        smiles = list(smiles)
        todo = [s for s in dict.fromkeys(smiles) if s not in self.cache and Chem.MolFromSmiles(s) is not None]
        if todo:
            print(f"   GF: predicting {len(todo)} new molecules (chemprop) ...")
            out = self.g.predict(todo, "e103")
            self.cache.update(dict(zip(todo, out)))
            pickle.dump(self.cache, open(self.path, "wb"))
        return np.array([self.cache.get(s, np.nan) for s in smiles], float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=3000)
    ap.add_argument("--per-pos", type=int, default=50)
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    rng = np.random.default_rng(SEED)
    scorer, devset = build_scorer(R, P_, a.workers, False)
    gf = GF(R, a.workers)
    sp = pd.read_csv(P_ / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    ydev = dev["label"].to_numpy().astype(int)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), ydev)
    b0s = lambda smi: b0.decision_function(scal.transform(props(list(smi))))

    # ---------------- pool and standardisation
    pool = []
    for s in pd.read_csv(P_ / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm = props(pool)
    print(f"decoy pool {len(pool)}: scoring (standing models + GF) ...")
    sp_pool = scorer(pool)
    gf_pool = gf(pool)
    mu = {"C2": sp_pool["C2"].mean(), "GF": np.nanmean(gf_pool)}
    sd = {"C2": sp_pool["C2"].std() + 1e-9, "GF": np.nanstd(gf_pool) + 1e-9}

    def models(S, g):
        zc, zg = (S["C2"] - mu["C2"]) / sd["C2"], (g - mu["GF"]) / sd["GF"]
        return {"C2": S["C2"], "BAG8": S["BAG8"], "GF": g, "EN_GF": (zc + zg) / 2, "B0": S["B0"]}

    M_pool = models(sp_pool, gf_pool)
    b_pool = M_pool["B0"]
    KEYS = ("C2", "BAG8", "GF", "EN_GF")

    def shares(pos, own, M, Mpool):
        idx = np.arange(len(pos))
        per = {k: np.array([share(M[k][i], Mpool[k][own[i]]) for i in idx]) for k in KEYS}
        per["B0"] = np.array([share(M["B0"][i], Mpool["B0"][own[i]]) for i in idx])
        return per

    # ---------------- Icagen
    c_ = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src_, smi_ = col(c_, "source"), col(c_, "smiles", "bindingdb_smiles", "smiles_std")
    c_ = c_[c_[src_].isin(PASSED)]
    if "new_positive" in c_.columns:
        c_ = c_[c_["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c_[c_[smi_].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi_].drop_duplicates())
    lab_ic = butina(ic)[0]
    print(f"\n================ PART A: Icagen ({len(ic)} positives, {len(np.unique(lab_ic))} series) vs MLSMR decoys ================")
    own, _ = build_decoys(ic, pool, pm, a.per_pos)
    M_ic = models(scorer(ic), gf(ic))
    per = shares(ic, own, M_ic, M_pool)
    idx = np.arange(len(ic))
    cw = {k: cw_mean(per[k], lab_ic, idx) for k in KEYS + ("B0",)}
    b0_plain = float(per["B0"].mean())
    print("   cw-AUC: " + "  ".join(f"{k} {cw[k]:.3f}" for k in KEYS + ("B0",)) + f"   (B0 plain {b0_plain:.3f}; matching ok: {b0_plain <= BASELINE_B0})")
    rA = {}
    for nm, v, w in (("GF-C2", "GF", "C2"), ("EN_GF-C2", "EN_GF", "C2"), ("GF-BAG8", "GF", "BAG8"), ("EN_GF-BAG8", "EN_GF", "BAG8")):
        d, ci = cw_mean(per[v] - per[w], lab_ic, idx), boot(per[v], lab_ic, idx, a.n_boot, rng, w=per[w])
        rA[nm] = (d, ci[0], ci[1])
        print(f"   {nm:11s} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    gA = b0_plain <= BASELINE_B0 and all(rA[k][0] >= 0.02 and rA[k][1] > 0 for k in ("GF-BAG8", "EN_GF-BAG8"))
    print(f"   GATE A (GF - BAG8 and EN_GF - BAG8 >= +0.02 with lower bound > 0; matching ok): {gA}")
    print("   note: Icagen GF and C2 scores were seen in E69 before this declaration; BAG8 on Icagen (0.746) was seen in E69b")

    # ---------------- MEDCHEM pool, style
    print("\n================ PART B: style check (as E69b) ================")
    raw = pd.read_csv(P_ / "e63_medchem_pool.csv")
    hts_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None]
    bmk = pd.read_csv(P_ / "kv7_benchmark_compounds.csv")
    ang_all = [s_ for f in FILES.values() for s_ in load_smiles(R / f)]
    guard = hts_fp + [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in list(bmk["smiles"]) + ic + ang_all if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None]
    med = []
    for s_ in raw["smiles"].dropna():
        m_ = standardize(s_)
        if m_ is None or not (12 <= m_.GetNumHeavyAtoms() <= 50):
            continue
        if max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), guard)) >= 0.50:
            continue
        med.append(Chem.MolToSmiles(m_))
    med = list(dict.fromkeys(med))
    med_props, med_b = props(med), b0s(med)
    print(f"MEDCHEM pool {len(med)} after the E63 filter")
    rs_ = np.random.default_rng(SEED + 11)
    mi, li = rs_.choice(len(med), min(5000, len(med)), replace=False), rs_.choice(len(pool), 5000, replace=False)
    own_m, _ = build_decoys_m2(ic, med_props, med_b, b0s(ic), a.per_pos)
    need = sorted(set(mi.tolist()) | set(int(j) for j in np.concatenate([np.atleast_1d(o) for o in own_m])))
    smed = [med[j] for j in need]
    S_med_part = scorer(smed)
    M_med_part = models(S_med_part, gf(smed))
    pos_in = {j: k for k, j in enumerate(need)}
    sty = {}
    y_sty = np.r_[np.ones(len(mi)), np.zeros(len(li))]
    for k in ("C2", "BAG8", "GF", "EN_GF"):
        sty[k] = auc(y_sty, np.r_[M_med_part[k][[pos_in[j] for j in mi]], M_pool[k][li]])
    print("   style preference, AUC of the score for MEDCHEM vs MLSMR compounds (0.5 = none): " + "  ".join(f"{k} {sty[k]:.3f}" for k in sty))
    e1 = sty["GF"] <= 0.60 and (sty["GF"] - sty["C2"]) <= 0.10
    print(f"   (e1) GF style AUC <= 0.60 and <= C2 + 0.10: {e1}")
    # Icagen vs MEDCHEM decoys: shares against the MEDCHEM decoys that belong to each positive
    Mm = {k: np.full(len(med), np.nan) for k in M_med_part}
    for k in M_med_part:
        for j, v in zip(need, M_med_part[k]):
            Mm[k][j] = v
    perm = shares(ic, own_m, M_ic, Mm)
    cwm = {k: cw_mean(perm[k], lab_ic, idx) for k in KEYS + ("B0",)}
    print("   Icagen vs MEDCHEM decoys: " + "  ".join(f"{k} {cwm[k]:.3f}" for k in KEYS + ("B0",)) + f"   (B0 plain {float(perm['B0'].mean()):.3f}; robustness check, matching imperfect, E63b)")
    d2, ci2 = cw_mean(perm["GF"] - perm["C2"], lab_ic, idx), boot(perm["GF"], lab_ic, idx, a.n_boot, rng, w=perm["C2"])
    d3, ci3 = cw_mean(perm["EN_GF"] - perm["C2"], lab_ic, idx), boot(perm["EN_GF"], lab_ic, idx, a.n_boot, rng, w=perm["C2"])
    print(f"   GF - C2 {d2:+.3f} [{ci2[0]:+.3f}, {ci2[1]:+.3f}];  EN_GF - C2 {d3:+.3f} [{ci3[0]:+.3f}, {ci3[1]:+.3f}]")
    e2 = d2 >= 0.03 and ci2[0] > 0
    print(f"   (e2) GF - C2 >= +0.03 with lower bound > 0 against MEDCHEM decoys: {e2}")
    gB = e1 and e2
    print(f"   GATE B (e1 and e2): {gB}")

    # ---------------- Part C: screen side
    print("\n================ PART C: screen side (non-dev; Angelini not used) ================")
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "H_art", "R"])].reset_index(drop=True)
    g78 = gf(list(s78["smi"]))
    zc, zg = (s78["C2"].to_numpy(float) - mu["C2"]) / sd["C2"], (g78 - mu["GF"]) / sd["GF"]
    sc78 = {"BAG8": s78["BAG8"].to_numpy(float), "C2": s78["C2"].to_numpy(float), "B0": s78["B0"].to_numpy(float), "GF": g78, "EN_GF": (zc + zg) / 2}
    grp = s78["group"].to_numpy()
    mols = [Chem.MolFromSmiles(x) for x in s78["smi"]]
    lab78 = butina_labels(mols)
    ids = np.unique(lab78)
    mem = {c: np.where(lab78 == c)[0] for c in ids}
    MC = ["BAG8", "C2", "B0", "GF", "EN_GF"]

    def aucs(ix):
        o = {}
        for m in MC:
            for nm, g1, g0 in (("PvsR", "P", "R"), ("PvsH", "P", "H_art")):
                sel = ix[np.isin(grp[ix], [g1, g0])]
                o[(nm, m)] = auc((grp[sel] == g1).astype(int), sc78[m][sel])
        return o
    pt = aucs(np.arange(len(s78)))
    bs = [aucs(np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])) for _ in range(a.n_boot)]
    print(f"   E78 non-dev groups: P {int((grp == 'P').sum())}, H_art {int((grp == 'H_art').sum())}, R {int((grp == 'R').sum())}")
    for nm, lbl in (("PvsR", "P vs R"), ("PvsH", "P vs H_art")):
        print(f"   {lbl:11s} " + "  ".join(f"{m} {pt[(nm, m)]:.3f}" for m in MC))
    inc = {}
    for nm in ("PvsR", "PvsH"):
        for m in ("GF", "EN_GF"):
            arr = np.array([b[(nm, m)] - b[(nm, "BAG8")] for b in bs])
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            inc[(nm, m)] = (pt[(nm, m)] - pt[(nm, "BAG8")], lo, hi)
            print(f"   {m} - BAG8, {'P vs R' if nm == 'PvsR' else 'P vs H_art'}: {inc[(nm, m)][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    sel = np.isin(grp, ["P", "H_art"])
    art = (grp[sel] == "H_art").astype(float)
    labp = butina_labels([m for m, s_ in zip(mols, sel) if s_])
    print("   top-50 artefact share (pool P + H_art; E100 rule; pool share %.1f %%):" % (100 * art.mean()))
    for m in ("BAG8", "GF", "EN_GF"):
        print(f"      {m:6s} {100 * share_top(art, sc78[m][sel], 50):.1f} %")

    print("\n   within-series AUC (screen series of E86/E95, BROAD labels, dev excluded by CID)")
    raw_s, smi_col = load_screen(ext)
    cidc = [c for c in sp.columns if c.lower() in ("cid", "pubchem_cid")]
    devcids = set(pd.to_numeric(sp.loc[sp["split"] == "dev", cidc[0]], errors="coerce").dropna().astype(int))
    prim_act, prim_in = raw_s["out"].eq("active").to_numpy(), raw_s["out"].eq("inactive").to_numpy()
    art_ = raw_s["r82"].eq("active").to_numpy()
    conf = prim_act & raw_s["r87"].eq("active").to_numpy() & ~art_
    unret = prim_act & raw_s["r87"].isna().to_numpy()
    mol_raw = [Chem.MolFromSmiles(x) if isinstance(x, str) else None for x in raw_s[smi_col]]
    ok = np.array([m is not None for m in mol_raw])
    fps = [MG.GetFingerprint(m) if m is not None else DataStructs.ExplicitBitVect(2048) for m in mol_raw]
    usable = ok & ~raw_s["cid"].isin(devcids).to_numpy() & (prim_in | conf | unret)
    series = build_series(fps, np.where(usable & (conf | unret))[0])
    ser = []
    for k, (members, near) in enumerate(series):
        ix_ = np.array([i for i in near if usable[i]])
        if len(ix_) == 0:
            continue
        is_a = conf[ix_] | unret[ix_]
        keep = is_a | prim_in[ix_]
        if int(is_a.sum()) >= MIN_A and int((~is_a & prim_in[ix_]).sum()) >= MIN_I:
            sm = []
            for i in ix_[keep]:
                try:
                    mm = standardize(raw_s.loc[i, smi_col])
                    sm.append(Chem.MolToSmiles(mm) if mm is not None else None)
                except Exception:
                    sm.append(None)
            yy = is_a[keep].astype(int)
            okm = np.array([s is not None for s in sm])
            if okm.sum() >= 8 and yy[okm].sum() >= MIN_A:
                ser.append(([s for s in sm if s], yy[okm]))
    allsm = list(dict.fromkeys(s for sm, _ in ser for s in sm))
    print(f"   qualifying series {len(ser)} (E86 had 35); scoring {len(allsm)} compounds")
    S_all = scorer(allsm)
    G_all = gf(allsm)
    M_all = models(S_all, G_all)
    where = {s: i for i, s in enumerate(allsm)}
    rows = []
    for sm, yy in ser:
        ii = [where[s] for s in sm]
        rows.append({m: auc(yy, M_all[m][ii]) for m in ("BAG8", "B0", "GF", "EN_GF")})
    SR = pd.DataFrame(rows)
    gC_series = False
    if len(SR) >= MIN_SERIES:
        arr = SR[["BAG8", "B0", "GF", "EN_GF"]].to_numpy(float)
        bi = rng.integers(0, len(arr), (a.n_boot, len(arr)))
        bb = arr[bi].mean(axis=1)
        mean = arr.mean(axis=0)
        print("   mean within-series AUC: " + "  ".join(f"{m} {mean[i]:.3f}" for i, m in enumerate(("BAG8", "B0", "GF", "EN_GF"))))
        for i, m in ((2, "GF"), (3, "EN_GF")):
            lo, hi = np.percentile(bb[:, i] - bb[:, 0], [2.5, 97.5])
            print(f"   {m} - BAG8: {mean[i] - mean[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        gC_series = (mean[3] - mean[0]) >= -0.01
    else:
        print(f"   only {len(SR)} series: descriptive")

    print("\n   potency ranking (descriptive, no gate): Spearman rho per set, 12 E87 groups + 3 gated panels, leave nothing trained here")
    d = add_labels(load_all(R))
    d["in_dev"] = d["std"].isin(devset)
    ex = d[d["rel"].eq("=")]
    cnt = ex.groupby("assay_chembl_id")["molecule_chembl_id"].nunique()
    ev = ex[~ex["in_dev"] & ex["assay_chembl_id"].map(cnt).ge(3)]
    gg = ev.groupby("assay_chembl_id").agg(n=("p", "size"), rng=("p", lambda s: s.max() - s.min())).reset_index()
    gg = gg[(gg["n"] >= MIN_GROUP) & (gg["rng"] >= MIN_RANGE)]
    sets = []
    for assay in gg["assay_chembl_id"]:
        e = ev[ev["assay_chembl_id"] == assay].drop_duplicates("std")
        sets.append((assay, "group", list(e["std"]), e["p"].to_numpy(float)))
    for name, f, kind, gated in PANELS:
        pdf = pd.read_csv(R / f)
        pdf["y"] = [parse_potency(t, kind) for t in pdf["value_printed"]]
        pdf["std"] = [std_smiles(x) for x in pdf["smiles"]]
        pdf = pdf.dropna(subset=["y", "std"]).drop_duplicates("std")
        pdf = pdf[~pdf["std"].isin(devset)]
        if len(pdf) >= 6 and pdf["y"].nunique() >= 4:
            sets.append((name, "panel" if gated else "panel_separate", list(pdf["std"]), pdf["y"].to_numpy(float)))
    allp = list(dict.fromkeys(s for _, _, sm, _ in sets for s in sm))
    Mp = models(scorer(allp), gf(allp))
    wp = {s: i for i, s in enumerate(allp)}
    prow = []
    for nm, kind, sm, yv in sets:
        ii = [wp[s] for s in sm]
        prow.append({"set": nm, "kind": kind, **{m: spear(yv, Mp[m][ii]) for m in ("BAG8", "B0", "GF", "EN_GF")}})
    PT = pd.DataFrame(prow)
    PT.to_csv(R / "e103_potency_sets.csv", index=False)
    mainp = PT[PT["kind"].isin(["group", "panel"])]
    print(f"   pooled mean rho over {len(mainp)} sets: " + "  ".join(f"{m} {mainp[m].mean():+.3f}" for m in ("BAG8", "B0", "GF", "EN_GF")))
    for sub in ("group", "panel"):
        s_ = PT[PT["kind"] == sub]
        print(f"   {sub} (n {len(s_)}): " + "  ".join(f"{m} {s_[m].mean():+.3f}" for m in ("BAG8", "B0", "GF", "EN_GF")))
    sep = PT[PT["kind"] == "panel_separate"]
    if len(sep):
        print("   Musella (separate): " + "  ".join(f"{m} {sep[m].iloc[0]:+.2f}" for m in ("BAG8", "B0", "GF", "EN_GF")))

    # ---------------- readings
    gC_noharm = inc[("PvsR", "EN_GF")][0] >= -0.01 and gC_series
    gC_benefit = inc[("PvsH", "EN_GF")][0] >= 0.03 and inc[("PvsH", "EN_GF")][1] > 0
    print("\n== PRE-DECLARED READINGS (E103), descriptive; nothing adopted ==")
    print(f"   GATE A (Icagen, BAG8 as control): {gA}")
    print(f"   GATE B (style: e1 and e2): {gB}")
    print(f"   GATE C (no harm on the screen side: EN_GF P vs R >= BAG8 - 0.01 and within-series mean >= BAG8 - 0.01): {gC_noharm} (P vs R {inc[('PvsR', 'EN_GF')][0]:+.3f})")
    print(f"   GATE D (benefit: EN_GF - BAG8 on P vs H_art >= +0.03 with paired cluster-bootstrap lower bound > 0): {gC_benefit} ({inc[('PvsH', 'EN_GF')][0]:+.3f} [{inc[('PvsH', 'EN_GF')][1]:+.3f}, {inc[('PvsH', 'EN_GF')][2]:+.3f}])")
    print(f"   A and B and C: {gA and gB and gC_noharm}  (EN_GF robust and not harmful on the screen side); D is reported separately")


if __name__ == "__main__":
    main()
