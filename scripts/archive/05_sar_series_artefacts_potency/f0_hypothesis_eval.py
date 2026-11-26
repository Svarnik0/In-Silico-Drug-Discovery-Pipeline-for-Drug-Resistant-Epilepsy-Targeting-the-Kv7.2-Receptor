#!/usr/bin/env python
"""
E107: is part of the AID 2239 hit signal an F0 (baseline fluorescence) effect, and do F0-dependent hits carry more parental artefacts? Declared in docs/experiment_log.md BEFORE it is run. Label-free adjustment (no model is trained, nothing is fitted to P / H_art labels); no Angelini data.
Background: the AID 2239 readout is F(max-min)/F0, so a modest fall in F0 (inside the +-3 SD window that the activity rule allows) inflates the ratio without any change in Tl+ entry. The columns used are the per-compound B-score of the potentiator ratio and the B-score of the initial intensity (potentiator intensity) of AID 2239.
  T0  mechanical dependence: Spearman rho(ratio B-score, intensity B-score) among library compounds inside the intensity window. Condition: rho <= -0.10, otherwise F0 has no material effect on the ratio in this data and the hypothesis ends (G1 is then not evaluated).
  F0-adjusted ratio: residual of the linear regression of the ratio B-score on the intensity B-score (fitted on in-window compounds). A primary active is 'F0-independent' if its adjusted ratio >= 3 SD of the adjusted ratio (library, in-window), 'F0-dependent' otherwise.
  G1  Population: unique structures of P and of H_art that are ALSO 2287-active (both groups passed the same confirmation, as in E98). Compare the artefact share (H_art / (P + H_art)) between the F0-dependent and the F0-independent group.
      Gate: each group n >= 40 and share(F0-dependent) - share(F0-independent) >= +0.10 with Butina-0.50 cluster-bootstrap lower bound > 0.
  Descriptive: P vs H_art AUC of the intensity B-score (H_art lower), of the raw ratio B-score and of the adjusted ratio; dev / non-dev split of the share difference.
Usage: python scripts/f0_hypothesis_eval.py [--n-boot 3000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from artefact_alternatives_eval import load_pool
from artefact_rules_eval import butina_labels
from common import DIRS, ensure_directories
from pubchem_kcnq2_fetch import outcome, per_cid, table
from transfer_chembl_test import SEED

RHO_G, DIFF_G, MIN_N = -0.10, 0.10, 40


def f0_adjust(ratio, inten):
    """returns window mask, slope, intercept, adjusted ratio (all compounds), SD of the adjusted ratio inside the window"""
    c = np.nanmedian(inten)
    sdi = np.nanstd(inten)
    inw = np.abs(inten - c) <= 3 * sdi
    b, a = np.polyfit(inten[inw], ratio[inw], 1)
    adj = ratio - (a + b * inten)
    return inw, b, a, adj, float(np.std(adj[inw]))


def pick(cols, must, prefer):
    c = [x for x in cols if all(m in x.lower() for m in must)]
    c2 = [x for x in c if all(p in x.lower() for p in prefer)]
    return (c2 or c or [None])[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=3000)
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    rng = np.random.default_rng(SEED)
    raw = table(2239, ext)
    raw["out"] = outcome(raw)
    raw["cid"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["cid"]).drop_duplicates("cid").reset_index(drop=True)
    raw["cid"] = raw["cid"].astype(int)
    rc = pick(list(raw.columns), ["ratio"], ["b score"])
    ic = pick(list(raw.columns), ["intensity"], ["b score"])
    print(f"ratio column: {rc};  intensity column: {ic}")
    if rc is None or ic is None:
        raise SystemExit(f"columns not found: {list(raw.columns)} (stop)")
    raw["ratio"] = pd.to_numeric(raw[rc], errors="coerce")
    raw["inten"] = pd.to_numeric(raw[ic], errors="coerce")
    d = raw.dropna(subset=["ratio", "inten"]).reset_index(drop=True)
    inw, b, a0, adj, sd_adj = f0_adjust(d["ratio"].to_numpy(float), d["inten"].to_numpy(float))
    act = d["out"].eq("active").to_numpy()
    print(f"compounds with both columns {len(d)}; inside the intensity window {inw.mean():.3f}; primary actives {int(act.sum())}, of which inside the window {inw[act].mean():.3f}")
    rho = float(spearmanr(d.loc[inw, "ratio"], d.loc[inw, "inten"])[0])
    t0 = rho <= RHO_G
    print(f"\nT0 Spearman rho(ratio B-score, intensity B-score), in-window library: {rho:+.3f}; slope {b:+.3f}  CONDITION T0 (rho <= {RHO_G}): {t0}")
    d["adj"] = adj
    d["indep"] = d["adj"] >= 3 * sd_adj

    g, y, _ = load_pool(R)
    g = g.merge(d[["cid", "ratio", "inten", "adj", "indep"]], on="cid", how="left")
    t87 = per_cid(table(2287, ext))
    g["r87"] = g["cid"].map(t87)
    sp = pd.read_csv(P_ / "hts_split.csv")
    cc = [c for c in sp.columns if c.lower() in ("cid", "pubchem_cid")][0]
    devc = set(pd.to_numeric(sp.loc[sp["split"] == "dev", cc], errors="coerce").dropna().astype(int))
    g["dev"] = g["cid"].isin(devc)
    g["art"] = (g["group"] == "H_art").astype(int)
    keep = g["r87"].eq("active") & g["adj"].notna()
    h = g[keep].reset_index(drop=True)
    print(f"\nG1 population: P and H_art that are 2287-active and have both screen columns: P {int((h['art'] == 0).sum())}, H_art {int((h['art'] == 1).sum())}")
    mols = [Chem.MolFromSmiles(s) for s in h["smi"]]
    lab = butina_labels(mols)

    def stats(ix):
        sub = h.iloc[ix]
        dep, ind = sub[~sub["indep"]], sub[sub["indep"]]
        sd_, si_ = (dep["art"].mean() if len(dep) else np.nan), (ind["art"].mean() if len(ind) else np.nan)
        return len(dep), len(ind), sd_, si_, sd_ - si_

    n_dep, n_ind, s_dep, s_ind, diff = stats(np.arange(len(h)))
    print(f"   F0-dependent (adjusted ratio < 3 SD): n {n_dep}, artefact share {s_dep:.3f};  F0-independent: n {n_ind}, share {s_ind:.3f};  difference {diff:+.3f}")
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    bs = []
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        r = stats(ix)
        if r[0] and r[1]:
            bs.append(r[4])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    g1 = t0 and n_dep >= MIN_N and n_ind >= MIN_N and diff >= DIFF_G and lo > 0
    print(f"   difference [{lo:+.3f}, {hi:+.3f}]   GATE G1 (T0 and each n >= {MIN_N} and diff >= +{DIFF_G} and lower bound > 0): {g1}")
    for nm, m in (("dev", h["dev"].to_numpy()), ("non-dev", ~h["dev"].to_numpy())):
        r = stats(np.where(m)[0])
        print(f"   (descriptive) {nm}: F0-dependent n {r[0]}, share {r[2]:.3f}; independent n {r[1]}, share {r[3]:.3f}; diff {r[4]:+.3f}")
    ya = h["art"].to_numpy()
    for nm, col in (("intensity B-score", "inten"), ("raw ratio B-score", "ratio"), ("F0-adjusted ratio", "adj")):
        v = h[col].to_numpy(float)
        print(f"   (descriptive) AUC for ranking H_art above P by a LOWER {nm}: {roc_auc_score(ya, -v):.3f}  (0.5 = none)")
    h.to_csv(R / "e107_f0_table.csv", index=False)
    print("\n== PRE-DECLARED READING (E107), descriptive; nothing adopted ==")
    print(f"   T0 {t0}   G1 {g1}")
    if not t0:
        print("   F0 has no material mechanical effect on the ratio in these data: the F0 hypothesis ends here.")
    elif not g1:
        print("   F0 affects the ratio but F0-dependence does not mark artefacts (or the data cannot show it): not shown.")


if __name__ == "__main__":
    main()
