#!/usr/bin/env python
"""
E63 / E63b: yardstick repair. Does C2 rank external Kv7 openers above STYLE-MATCHED decoys (published med-chem compounds that are not Kv7 openers), and is the test adequate?
This is the CORRECTED version (E63b, declared in docs/experiment_log.md before it was run); the E63 version is style_matched_eval_v1.py. Nothing is trained or tuned for the models: plain C2, B0 and NN are scored as fitted on dev HTS.
Test sets (each evaluated alone, own decoys): icagen, s2, s3, s5a, s5b (patent novel positives), chembl_potent (unique opener_potent), chembl_far (max Tanimoto < 0.40 to the HTS positives).
Decoy sources (both run): MLSMR (pool of E53d/E54d) and MEDCHEM (data/processed/e63_medchem_pool.csv; filter: standardised, 12-50 heavy atoms, no compound with max Tanimoto >= 0.50 to any HTS positive, benchmark compound or test positive).
Matching: M2 (primary, eligible): 300 nearest unused pool compounds on 8 z-scored properties per positive (hardest first), of which the 50 with the closest B0 decision value; M1 (E63, Euclidean nearest 50) printed for continuity only.
ADEQUACY (per set, source, M2): A1 B0 plain AUC in [0.42, 0.58]; A2' style probe: logistic regression on Morgan bits separating MEDCHEM from MLSMR pool compounds (no Kv7 openers in its training data), cross-fitted in 2 folds;
  validity V = out-of-fold probe AUC >= 0.90; A2' = AUC of the style score, positives vs the set's decoys, in [0.40, 0.60]. Inadequate cells: NO VERDICT.
Readings: per adequate set with >= 6 series the E53d rule; Y1 (chembl_potent, MEDCHEM, M2, adequate): C2 >= 0.65 & lower bound > 0.5 & C2 - B0 >= 0.10 -> decoy artefact; C2 < 0.55 -> real; else inconclusive; Y2 none adequate on MEDCHEM -> repair failed; Y3 NN vs C2 printed.
Usage: python scripts/style_matched_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import FILES, build_decoys, load_smiles
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def bits(fps):
    arr = np.zeros((len(fps), 2048), np.uint8)
    for i, f in enumerate(fps):
        DataStructs.ConvertToNumpyArray(f, arr[i])
    return arr


def build_decoys_m2(pos, pool_props, b_pool, b_pos, per_pos, ncand=300):
    """M2: 300 nearest unused pool compounds on 8 z-scored properties, of which the per_pos with the closest B0 value; hardest positive first; disjoint."""
    pp = props(pos)
    sc = StandardScaler().fit(np.vstack([pp, pool_props]))
    zp, zm = sc.transform(pp), sc.transform(pool_props)
    used = np.zeros(len(zm), bool)
    k = min(per_pos, max(1, len(zm) // (2 * len(pos))))
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos))])
    own = {}
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        cand = np.argsort(d)[:max(ncand, k)]
        idx = cand[np.argsort(np.abs(b_pool[cand] - b_pos[i]))[:k]]
        used[idx] = True
        own[int(i)] = idx
    return own, k


def style_probe(pools, rng):
    """cross-fitted style probe MEDCHEM vs MLSMR on Morgan bits; returns out-of-fold scores for both pools, a function scoring new fingerprints (mean of both folds), and the OOF AUC"""
    Xm, Xl = bits(pools["MEDCHEM"]["fps"]), bits(pools["MLSMR"]["fps"])
    fm, fl = rng.integers(0, 2, len(Xm)), rng.integers(0, 2, len(Xl))
    oof_m, oof_l, models = np.zeros(len(Xm)), np.zeros(len(Xl)), []
    for k in (0, 1):
        trm, trl = fm != k, fl != k
        Xt = np.vstack([Xm[trm], Xl[trl]])
        yt = np.r_[np.ones(trm.sum()), np.zeros(trl.sum())]
        m = LogisticRegression(max_iter=200, C=0.05, class_weight="balanced").fit(Xt, yt)
        models.append(m)
        oof_m[~trm] = m.decision_function(Xm[~trm])
        oof_l[~trl] = m.decision_function(Xl[~trl])
    auc = float(roc_auc_score(np.r_[np.ones(len(Xm)), np.zeros(len(Xl))], np.r_[oof_m, oof_l]))
    score_new = lambda fps: np.mean([m.decision_function(bits(fps)) for m in models], axis=0)
    return {"MEDCHEM": oof_m, "MLSMR": oof_l}, score_new, auc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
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
    model = fit(matrix(counts, desc, keep), y, par)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    hts_pos_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    dev_pos_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev.loc[dev["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]

    # ---------------- test sets ----------------
    sets = {}
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    sets["icagen"] = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    for n_, f in FILES.items():
        sets[n_] = load_smiles(R / f)
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[[Chem.MolFromSmiles(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    ikc = "inchikey" if "inchikey" in bm.columns else bm.columns[0]
    pot = bm[bm["class"] == "opener_potent"].drop_duplicates(ikc).reset_index(drop=True)
    sets["chembl_potent"] = list(pot["smiles"])
    ps = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), hts_pos_fp)) for s in pot["smiles"]])
    sets["chembl_far"] = [s for s, v in zip(pot["smiles"], ps) if v < 0.40]
    print("Test sets: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))

    # ---------------- pools ----------------
    mls = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            mls.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    mls = list(dict.fromkeys(mls + locked))
    mpath = P / "e63_medchem_pool.csv"
    if not mpath.exists():
        raise SystemExit("data/processed/e63_medchem_pool.csv not found: run scripts/build_medchem_pool.py first.")
    raw = pd.read_csv(mpath)
    guard = hts_pos_fp + [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in bm["smiles"]] + [MG.GetFingerprint(Chem.MolFromSmiles(s)) for v in sets.values() for s in v]
    med = []
    for s in raw["smiles"].dropna():
        m_ = standardize(s)
        if m_ is None or not (12 <= m_.GetNumHeavyAtoms() <= 50):
            continue
        smi_ = Chem.MolToSmiles(m_)
        if max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), guard)) >= 0.50:
            continue
        med.append(smi_)
    med = list(dict.fromkeys(med))
    print(f"Pools: MLSMR {len(mls)}; MEDCHEM {len(med)} after the filter (from {len(raw)} downloaded)")
    if len(med) < 3000:
        raise SystemExit("MEDCHEM pool smaller than 3,000 after the filter: too small; the decoy repair cannot be run. Increase --max-pages / targets in build_medchem_pool.py.")

    pools = {}
    for nm, lst in (("MLSMR", mls), ("MEDCHEM", med)):
        cc, dd = compute_features(lst, a.workers)
        fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in lst]
        pools[nm] = {"smi": lst, "props": props(lst), "c2": model.predict_proba(matrix(cc, dd, keep))[:, 1], "b0": b0.decision_function(scal.transform(props(lst))),
                     "nn": np.array([max(DataStructs.BulkTanimotoSimilarity(f, dev_pos_fp)) for f in fps]), "fps": fps}

    print("\nFitting the style probe (MEDCHEM vs MLSMR, 2-fold cross-fit) ...")
    probe_oof, probe_new, probe_auc = style_probe(pools, rng)
    valid = probe_auc >= 0.90
    print(f"Probe out-of-fold AUC {probe_auc:.3f} (validity V needs >= 0.90): {'valid' if valid else 'NOT VALID, A2 cannot be evaluated'}")

    verdict = lambda m, lo, lb, d: "GENERALISES" if (m >= 0.65 and lo > 0.5 and lb > 0.5 and d >= 0.10) else "FAILS" if m < 0.55 else "INCONCLUSIVE"
    out, table = {"probe_auc": probe_auc}, []
    print(f"\n{'set':14s}{'decoys':8s}{'match':6s}{'n':>4s}{'ser':>4s}{'B0 plain':>9s}{'styleAUC':>9s}{'adeq':>6s}{'C2 cw-AUC':>10s}{'95% CI':>16s}{'B0 cw':>7s}{'NN cw':>7s}  reading")
    for name, pos in sets.items():
        if len(pos) < 5:
            continue
        lab, pfps = butina(pos)
        pcn, pdn = compute_features(pos, a.workers)
        c2p = model.predict_proba(matrix(pcn, pdn, keep))[:, 1]
        b0p = b0.decision_function(scal.transform(props(pos)))
        nnp = np.array([max(DataStructs.BulkTanimotoSimilarity(f, dev_pos_fp)) for f in pfps])
        stp = probe_new(pfps)
        idx = np.arange(len(pos))
        for nm in ("MLSMR", "MEDCHEM"):
            pl = pools[nm]
            for mt in ("M2", "M1"):
                if mt == "M2":
                    own, k = build_decoys_m2(pos, pl["props"], pl["b0"], b0p, a.per_pos)
                else:
                    own, k = build_decoys(pos, pl["smi"], pl["props"], a.per_pos)
                per = {kk: np.array([share(sc[i], pl[key][own[i]]) for i in idx]) for kk, sc, key in (("c2", c2p, "c2"), ("b0", b0p, "b0"), ("nn", nnp, "nn"))}
                b0plain = float(per["b0"].mean())
                dec_ids = np.concatenate([own[i] for i in idx])
                st = float(roc_auc_score(np.r_[np.ones(len(idx)), np.zeros(len(dec_ids))], np.r_[stp, probe_oof[nm][dec_ids]]))
                a1 = 0.42 <= b0plain <= 0.58
                a2 = valid and 0.40 <= st <= 0.60
                adequate = a1 and a2
                m, bb, nnm = cw_mean(per["c2"], lab, idx), cw_mean(per["b0"], lab, idx), cw_mean(per["nn"], lab, idx)
                lo, hi = boot(per["c2"], lab, idx, a.n_boot, rng)
                ns = len(np.unique(lab))
                big = np.argmax(np.bincount(lab))
                sub = idx[lab != big]
                lb = boot(per["c2"], lab, sub, a.n_boot, rng)[0] if len(np.unique(lab[sub])) > 1 else float("nan")
                if mt == "M1":
                    rd = "(M1, continuity only)"
                elif not adequate:
                    rd = "NO VERDICT (" + ", ".join(x for x, ok in (("A1 fails", a1), ("A2' fails", a2)) if not ok) + ")"
                elif ns < 6:
                    rd = "descriptive (< 6 series)"
                else:
                    rd = verdict(m, lo, lb, m - bb)
                print(f"{name:14s}{nm:8s}{mt:6s}{len(pos):4d}{ns:4d}{b0plain:9.3f}{st:9.3f}{'yes' if adequate else 'NO':>6s}{m:10.3f}  [{lo:5.3f},{hi:5.3f}]{bb:7.3f}{nnm:7.3f}  {rd}")
                out[f"{name}/{nm}/{mt}"] = {"n": len(pos), "series": ns, "k": k, "b0_plain": b0plain, "style_auc": st, "adequate": bool(adequate), "c2": m, "ci": [lo, hi], "b0": bb, "nn": nnm, "reading": rd}
                if mt == "M2":
                    table.append((name, nm, adequate, m, lo, bb, nnm))
    print("\n== PRE-DECLARED READINGS (M2 only) ==")
    ad = [t for t in table if t[1] == "MEDCHEM" and t[2]]
    if not ad:
        print("Y2: no set is adequate on MEDCHEM with M2: the yardstick repair FAILED again; the library-style confound stays unresolved.")
        y1 = "no verdict (Y2)"
    else:
        print("Adequate MEDCHEM/M2 sets: " + ", ".join(t[0] for t in ad))
        y = [t for t in ad if t[0] == "chembl_potent"]
        if not y:
            y1 = "no verdict (chembl_potent not adequate)"
        else:
            _, _, _, m, lo, bb, nnm = y[0]
            y1 = ("the low ChEMBL score was a decoy artefact" if (m >= 0.65 and lo > 0.5 and m - bb >= 0.10) else "the low ChEMBL score is real" if m < 0.55 else "inconclusive")
            print(f"Y3: NN {nnm:.3f} vs C2 {m:.3f} on chembl_potent: " + ("no learned advantage over nearest-neighbour similarity there" if nnm >= m else "C2 above nearest-neighbour similarity"))
        print(f"Y1 (ChEMBL question): {y1}")
    out["Y1"] = y1
    (R / "style_matched_eval_v2.json").write_text(json.dumps(out, indent=2, default=float))
    print("Saved reports/style_matched_eval_v2.json")


if __name__ == "__main__":
    main()
