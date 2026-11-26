#!/usr/bin/env python
"""
E65: dose-response of random positive removal on Icagen (mechanism test, no adoption). Declared in docs/experiment_log.md BEFORE this script was run.
BASE = plain C2. Arm A: remove n random dev positives, n in 47, 94, 187, 281, 375 (seeds per level: --seeds, declared 5). Arm B: remove only thiocarbonyl positives, n in 30, 60, 120 (120 = all, one fit).
Frozen C2 parameters and features, dev HTS only. Icagen (80 positives) with 50 own matched decoys per positive (E62 allocation); cluster-weighted share outscored; per-positive shares averaged over seeds; paired series bootstrap vs BASE.
Readings (declared): arm A SCALES if Spearman(n, level mean) >= 0.8 and the largest gain >= +0.03 with lower bound > 0; PEAKS if the largest gain >= +0.03 but rho < 0.8; NONE if all gains < +0.03. A level with between-seed SD >= 0.03 is noisy.
Arm B: gain at n = 120 >= +0.03 with lower bound > 0 -> thiocarbonyl removal alone gives a gain, else not. Matching check B0 plain <= 0.58. Icagen only; Angelini and G-C not used.
Usage: python scripts/removal_dose_response.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--seeds 5] [--quick]     (about 36 fits; allow roughly an hour)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import build_decoys
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
THIO = Chem.MolFromSmarts("[#6]=[SX1]")
LEVELS_A = [47, 94, 187, 281, 375]
LEVELS_B = [30, 60, 120]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=5)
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
    X = matrix(counts, desc, keep)
    thio = np.array([Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(THIO) for s in dev["smiles_std"]])
    pos_idx = np.where(y == 1)[0]
    thio_idx = np.array([i for i in pos_idx if thio[i]])
    print(f"Dev positives {len(pos_idx)}, thiocarbonyl positives {len(thio_idx)}")

    # Icagen and decoys
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    lab, _ = butina(ic)
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    own, k = build_decoys(ic, pool, props(pool), a.per_pos)
    pcn, pdn = compute_features(pool, a.workers)
    Xpool = matrix(pcn, pdn, keep)
    icn, idn = compute_features(ic, a.workers)
    Xic = matrix(icn, idn, keep)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    bp, bpool = b0.decision_function(scal.transform(props(ic))), b0.decision_function(scal.transform(props(pool)))
    b0plain = float(np.mean([share(bp[i], bpool[own[i]]) for i in range(len(ic))]))
    print(f"Icagen {len(ic)} positives, {len(set(lab))} series, {k} decoys each; matching check B0 plain {b0plain:.3f} (<= 0.58): {'ok' if b0plain <= 0.58 else 'FAILED, no verdict'}")
    idx = np.arange(len(ic))

    def per_pos(model):
        sc, ps = model.predict_proba(Xic)[:, 1], model.predict_proba(Xpool)[:, 1]
        return np.array([share(sc[i], ps[own[i]]) for i in idx])

    def fit_removed(rem):
        m = np.ones(len(y), bool)
        m[rem] = False
        return fit(X[m], y[m], par)

    base = per_pos(fit(X, y, par))
    b_cw = cw_mean(base, lab, idx)
    print(f"BASE cw-AUC {b_cw:.3f} (E62: 0.700)")
    rows = []

    def level(arm, n, pool_idx, seeds):
        shares, cws = [], []
        for s in range(seeds):
            r = np.random.default_rng(SEED + 1000 * (1 if arm == "A" else 2) + 10 * n + s)
            rem = r.choice(pool_idx, n, replace=False) if n < len(pool_idx) else pool_idx
            p = per_pos(fit_removed(rem))
            shares.append(p)
            cws.append(cw_mean(p, lab, idx))
        mean_sh = np.mean(shares, axis=0)
        m = cw_mean(mean_sh, lab, idx)
        lo, hi = boot(mean_sh, lab, idx, a.n_boot, rng, w=base)
        sd = float(np.std(cws, ddof=1)) if len(cws) > 1 else float("nan")
        g = m - b_cw
        print(f"arm {arm}  n removed {n:3d} ({n / len(pos_idx):4.0%} of positives)  seeds {len(cws)}  cw-AUC {m:.3f}  gain {g:+.3f} [{lo:+.3f}, {hi:+.3f}]  between-seed SD {sd:.3f}{'  NOISY' if sd >= 0.03 else ''}")
        rows.append({"arm": arm, "n": n, "frac": n / len(pos_idx), "seeds": len(cws), "cw_auc": m, "gain": g, "lo": lo, "hi": hi, "sd": sd})

    print()
    for n in LEVELS_A:
        level("A", n, pos_idx, a.seeds)
    for n in LEVELS_B:
        level("B", n, thio_idx, 1 if n >= len(thio_idx) else a.seeds)

    A = [r for r in rows if r["arm"] == "A"]
    rho = spearmanr([r["n"] for r in A], [r["cw_auc"] for r in A])[0]
    top = max(A, key=lambda r: r["gain"])
    if not b0plain <= 0.58:
        ra = "NO VERDICT (matching inadequate)"
    elif top["gain"] >= 0.03 and rho >= 0.8 and top["lo"] > 0:
        ra = "SCALES"
    elif top["gain"] >= 0.03:
        ra = "PEAKS"
    else:
        ra = "NONE"
    b120 = [r for r in rows if r["arm"] == "B" and r["n"] == 120][0]
    rb = "removing the thiocarbonyl class alone gives a gain" if (b120["gain"] >= 0.03 and b120["lo"] > 0) else "no gain from thiocarbonyl removal alone"
    print(f"\n== PRE-DECLARED READINGS ==\nArm A: {ra}   (Spearman rho over levels {rho:+.2f}; largest gain {top['gain']:+.3f} at n = {top['n']}, lower bound {top['lo']:+.3f})\nArm B: {rb}")
    (R / "removal_dose_response.json").write_text(json.dumps({"base": b_cw, "b0_plain": b0plain, "rows": rows, "rho": rho, "arm_a": ra, "arm_b": rb}, indent=2, default=float))
    print("Saved reports/removal_dose_response.json")


if __name__ == "__main__":
    main()
