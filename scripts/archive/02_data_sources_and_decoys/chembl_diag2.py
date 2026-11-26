#!/usr/bin/env python
"""
E44b diagnostics (declared in docs/experiment_log.md BEFORE this script was run; declared after seeing the first chembl_diag.py output, see the disclosure there).
A  Reproduce G-C. The first run gave 95 compounds / 42 clusters instead of the inventory's 46 / 15, so it was not G-C. Tries scaffold-reference variants; uses the first that gives exactly 46 and 15; if none does, G-C is NOT reproduced and no verdict is given.
B  Matching quality: per-property standardised mean difference (G-C vs matched decoys) at each rung.
C  D1b: plain C2 vs property-matched MLSMR-style decoys with a declared ladder k = 50, 20, 10 decoys per positive (first rung with B0 plain AUC <= 0.58 is used; none -> no verdict). Verdict = patent rule: GENERALISES-like if C2 >= 0.65 AND lower bound > 0.5 AND lower bound without the largest cluster > 0.5 AND C2 - B0 >= 0.10; FAILS if C2 < 0.55; else INCONCLUSIVE.
D  D2b source detectability: out-of-fold AUC of a Morgan-count + descriptor model separating the ChEMBL potent openers from the ZINC decoys (group folds: positives by generic scaffold, decoys by hash), and of the 7 listed properties alone. >= 0.90 STRONG style signal; 0.75-0.90 MODERATE; < 0.75 WEAK. Also AUC of plain C2 separating ZINC decoys from matched MLSMR decoys (|AUC - 0.5| >= 0.10 = library-style effect on the decoy side).
Usage: python scripts/chembl_diag2.py [--workers 4] [--n-boot 5000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from chembl_diag import ik, mol, murcko
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import share
from gc_v2_decoys import props
from icagen_eval import MG, boot, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)

    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[[mol(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    bm["ik"] = [ik(s) for s in bm["smiles"]]
    pot_all = bm[bm["class"] == "opener_potent"].reset_index(drop=True)      # inventory counted ROWS (242), duplicates included
    hp = [MG.GetFingerprint(mol(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and mol(s) is not None]
    pot_all["max_sim"] = [max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(mol(s)), hp)) for s in pot_all["smiles"]]
    sim_ok = pot_all["max_sim"].to_numpy() < 0.40
    pot = pot_all.drop_duplicates("ik").reset_index(drop=True)
    print(f"opener_potent rows {len(pot_all)} (unique {len(pot)}); max Tanimoto < 0.40 to HTS positives: {sim_ok.sum()} rows (inventory: 147)")

    # ---------------- A: reproduce G-C ----------------
    kept = [s for s in sp["smiles_std"] if isinstance(s, str) and mol(s) is not None]
    extra = []
    for fn in ("hts_unused_inactives.csv", "hts_excluded.csv"):
        f = P / fn
        if f.exists():
            d_ = pd.read_csv(f)
            c_ = [c for c in d_.columns if "smiles" in c.lower()][0]
            for s in d_[c_].dropna():
                m_ = standardize(s)
                if m_ is not None:
                    extra.append(Chem.MolToSmiles(m_))
    print(f"scaffold references: kept {len(kept)}, extra (unused inactives + excluded) {len(extra)}")
    variants = {}
    for gen in (False, True):
        for nm, ref in (("kept", kept), ("kept+extra", kept + extra)):
            variants[f"{nm} / {'generic' if gen else 'plain'} Murcko"] = (gen, {murcko(s, gen) for s in ref})
    chosen = None
    for nm, (gen, refset) in variants.items():
        new = np.array([murcko(s, gen) not in refset for s in pot_all["smiles"]])
        sel = pot_all[sim_ok & new]
        ncl = len({murcko(s, True) for s in sel["smiles"]})
        print(f"  {nm:34s}: new scaffold {new.sum():3d} rows; G-C = {len(sel):3d} rows ({sel['ik'].nunique()} unique), {ncl:3d} generic clusters")
        if len(sel) == 46 and ncl == 15 and chosen is None:
            chosen = (nm, sel.drop_duplicates("ik").reset_index(drop=True))
    if chosen is None:
        print("\nG-C NOT reproduced by any variant (target 46 compounds / 15 clusters). Candidate files from the earlier inventory run:")
        for p in list(P.glob("*")) + list(R.glob("*")):
            if any(k in p.name.lower() for k in ("gold", "g_c", "gc_", "inventory")):
                print("  ", p)
        print("Send me the name of the file that holds the 46 G-C compounds; no verdict is given from this run.")
        return
    print(f"\nG-C reproduced with: {chosen[0]}")
    gc = chosen[1]
    gcs = list(gc["smiles"])
    lab = pd.factorize(pd.Series([murcko(s, True) for s in gcs]))[0]
    mem = np.arange(len(gcs))

    # ---------------- models and pools ----------------
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    model = fit(matrix(counts, desc, keep), y, par)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    c2 = lambda smi: model.predict_proba(matrix(*compute_features(list(smi), a.workers), keep))[:, 1]
    bb = lambda smi: b0.decision_function(scal.transform(props(list(smi))))
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and mol(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pp, pm_all = props(gcs), props(pool)
    sc = StandardScaler().fit(np.vstack([pp, pm_all]))
    zp, zm = sc.transform(pp), sc.transform(pm_all)
    c_pos, b_pos, c_pool, b_pool = c2(gcs), bb(gcs), c2(pool), bb(pool)

    def match(k):
        used = np.zeros(len(pool), bool)
        nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(gcs))])
        own = {}
        for i in np.argsort(-nn):
            d = np.linalg.norm(zm - zp[i], axis=1)
            d[used] = np.inf
            idx = np.argsort(d)[:k]
            used[idx] = True
            own[int(i)] = idx
        return own

    def cwci(v, members=mem):
        full = np.zeros(len(gcs))
        full[members] = v[members] if len(v) == len(gcs) else v
        return cw_mean(full, lab, members), *boot(full, lab, members, a.n_boot, rng)

    # ---------------- B and C: ladder ----------------
    used_rung = None
    for k in (50, 20, 10):
        own = match(k)
        dec = np.concatenate([own[i] for i in mem])
        per_c = np.array([share(c_pos[i], c_pool[own[i]]) for i in mem])
        per_b = np.array([share(b_pos[i], b_pool[own[i]]) for i in mem])
        smd = (pp.mean(0) - pm_all[dec].mean(0)) / pm_all[dec].std(0).clip(1e-9)
        print(f"\n== rung k = {k}: matched decoys {len(dec)}; B0 plain AUC {per_b.mean():.3f} (need <= 0.58) ==")
        print("   standardised mean difference per property (G-C minus matched decoys):", np.round(smd, 2).tolist())
        mc, lc, hc = cwci(per_c)
        mb, lb, hb = cwci(per_b)
        md, ld, hd = cwci(per_c - per_b)
        big = np.argmax(np.bincount(lab))
        sub = mem[lab != big]
        _, lsub, _ = cwci(per_c, sub) if len(sub) > 2 and lab.max() > 0 else (0, float("nan"), 0)
        print(f"   C2 cw-AUC {mc:.3f} [{lc:.3f}, {hc:.3f}]; B0 {mb:.3f}; C2-B0 {md:+.3f} [{ld:+.3f}, {hd:+.3f}]; C2 lower bound without the largest cluster {lsub:.3f}")
        if per_b.mean() <= 0.58:
            used_rung = k
            res = (mc, lc, lsub, md)
            break
    print("\n== D1b READING ==")
    if used_rung is None:
        d1 = "no verdict (no rung k = 50/20/10 reached B0 plain AUC <= 0.58)"
    else:
        mc, lc, lsub, md = res
        d1 = ("C2 RANKS the novel ChEMBL openers (G-C was misleading; rerun E33 against matched decoys)" if (mc >= 0.65 and lc > 0.5 and lsub > 0.5 and md >= 0.10)
              else "C2 FAILS on the novel ChEMBL openers (0.54 was not a decoy artefact)" if mc < 0.55 else "INCONCLUSIVE")
        d1 += f" [rung k = {used_rung}]"
    print("D1b:", d1)

    # ---------------- D: source detectability ----------------
    dc = pd.read_csv(P / "kv7_decoys.csv")
    scol = [c for c in dc.columns if "smiles" in c.lower()][0]
    zinc = [s for s in dc[scol] if mol(s) is not None]
    posl = list(pot["smiles"])
    allsmi = posl + zinc
    yy = np.array([1] * len(posl) + [0] * len(zinc))
    gp = np.array(list(pd.factorize(pd.Series([murcko(s, True) for s in posl]))[0] % 5) + list(np.arange(len(zinc)) % 5))
    cn, ds = compute_features(allsmi, a.workers)
    kp = np.where((cn > 0).sum(axis=0) >= 5)[0]
    Xf = matrix(cn, ds, kp)
    Xp = props(allsmi)
    oof_f, oof_p = np.zeros(len(yy)), np.zeros(len(yy))
    for tr, te in GroupKFold(n_splits=5).split(Xf, yy, gp):
        m1 = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=SEED).fit(Xf[tr], yy[tr])
        oof_f[te] = m1.predict_proba(Xf[te])[:, 1]
        s2 = StandardScaler().fit(Xp[tr])
        m2 = LogisticRegression(max_iter=2000).fit(s2.transform(Xp[tr]), yy[tr])
        oof_p[te] = m2.decision_function(s2.transform(Xp[te]))
    af, ap = roc_auc_score(yy, oof_f), roc_auc_score(yy, oof_p)
    print(f"\n== D2b: ChEMBL potent openers ({len(posl)}) vs ZINC decoys ({len(zinc)}) ==")
    print(f"out-of-fold AUC, fingerprints + descriptors: {af:.3f}; properties only: {ap:.3f}")
    own50 = match(20)
    mm = np.concatenate([own50[i] for i in mem])
    zc = c2(zinc)
    auc_zm = roc_auc_score(np.r_[np.ones(len(zc)), np.zeros(len(mm))], np.r_[zc, c_pool[mm]])
    print(f"plain C2 separating ZINC decoys (1) from matched MLSMR decoys (0): AUC {auc_zm:.3f}")
    d2 = "STRONG style signal" if af >= 0.90 else "MODERATE style signal" if af >= 0.75 else "WEAK style signal"
    print("D2b:", d2, "| decoy-side library-style effect:", "YES" if abs(auc_zm - 0.5) >= 0.10 else "no")
    (R / "chembl_diag2.json").write_text(json.dumps({"G-C": chosen[0], "D1b": d1, "D2b": d2, "fp_auc": af, "prop_auc": ap, "c2_zinc_vs_mlsmr": auc_zm}, indent=2, default=float))


if __name__ == "__main__":
    main()
