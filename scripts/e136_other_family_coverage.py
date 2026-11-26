#!/usr/bin/env python
"""
E136 (declared in docs/experiment_log.md BEFORE it is run): E134 put the W236L gap in the OTHER family (265 compounds, 21 RETAINED; within-family gap -0.182 [-0.323, -0.051]). Hypothesis D (domain coverage): the retained compounds of OTHER are simply farther from the dev positives (amide-rich chemistry the model has learned), so C2 ranks them low; if so, matching retained and lost compounds on closeness to the dev positives should remove most of the gap. Evaluation only; no training; uses reports/e134_family_table.csv (family, percentile 'pct' of C2, W236L status 'r58', standardised SMILES 'std', stratum) and the dev HTS positives of hts_split.csv.
Closeness: S = maximum Tanimoto (Morgan radius 2, 2048 bits) to any dev POSITIVE, excluding identical structures (so a dev compound does not match itself). Limit stated now: for DEV-stratum compounds, close analogues from the same cluster can sit among the dev positives, which inflates S for them; S is also reported by stratum.
Primary analysis (OTHER family only): nearest-neighbour matching on S without replacement of the pool: each RETAINED compound is compared with up to 5 LOST compounds closest in S within a caliper of 0.05 (dropped if none); matched gap = mean over kept retained compounds of (percentile - mean percentile of its matches). Cluster bootstrap (Butina 0.50 over OTHER, 2,000 resamples, matching redone in each resample) for the 95 % interval. Needs >= 10 retained compounds kept, else CANNOT BE RESOLVED.
Reading (fixed now): COVERAGE EXPLAINS if the matched gap >= -0.09 (at most half of -0.182); PERSISTS if the matched gap <= -0.14 and the interval's upper bound < 0; PARTLY otherwise.
Descriptive (no gate): Spearman of percentile with S in OTHER; median S of RETAINED vs LOST in OTHER and in ANILIDE + UREA_CARB; medians of MW, Crippen logP, TPSA, aromatic rings, Fsp3, H-bond donors for RETAINED vs LOST in OTHER; the list of the retained OTHER compounds with percentile and S (for the chemist review).
Predictions: COVERAGE EXPLAINS ~40 %; PARTLY ~35 %; PERSISTS ~20 %; CANNOT BE RESOLVED ~5 %. (E128b showed strength does not explain the gap; coverage is the more natural candidate.)
Usage: python scripts\\e136_other_family_coverage.py [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")
SEED = 2026
K, CALIPER, MIN_KEPT = 5, 0.05, 10
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def matched_gap(pct, ret, sim, k=K, cal=CALIPER):
    """returns (gap, kept retained count)"""
    li = np.where(~ret)[0]
    diffs = []
    for i in np.where(ret)[0]:
        d = np.abs(sim[li] - sim[i])
        ok = np.where(d <= cal)[0]
        if len(ok) == 0:
            continue
        near = li[ok[np.argsort(d[ok], kind="stable")[:k]]]
        diffs.append(pct[i] - pct[near].mean())
    return (float(np.mean(diffs)) if diffs else np.nan), len(diffs)


def max_sim(smis, pos_fps, pos_smis):
    pos_set = {s: i for i, s in enumerate(pos_smis)}
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            out.append(np.nan)
            continue
        sims = np.array(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(m), pos_fps))
        if s in pos_set:
            sims[pos_set[s]] = -1.0
        out.append(float(sims.max()))
    return np.array(out)


def props(smis):
    rows = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        rows.append(dict(MW=Descriptors.MolWt(m), logP=Crippen.MolLogP(m), TPSA=rdMolDescriptors.CalcTPSA(m), AroRings=rdMolDescriptors.CalcNumAromaticRings(m), Fsp3=rdMolDescriptors.CalcFractionCSP3(m), HBD=Lipinski.NumHDonors(m)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    from common import DIRS, ensure_directories
    from company_eval import butina
    ensure_directories()
    R, P_ = DIRS["reports"], DIRS["processed"]
    d = pd.read_csv(R / "e134_family_table.csv").reset_index(drop=True)
    sp = pd.read_csv(P_ / "hts_split.csv")
    pos = sp[(sp["split"] == "dev") & (sp["label"] == 1)]["smiles_std"].dropna().unique().tolist()
    pos_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in pos if Chem.MolFromSmiles(s) is not None]
    pos = [s for s in pos if Chem.MolFromSmiles(s) is not None]
    print(f"dev positives {len(pos_fps)}")
    d["S"] = max_sim(d["std"], pos_fps, pos)
    d = d[d["S"].notna()].reset_index(drop=True)
    ret = d["r58"].eq("active").to_numpy()
    pct, S, fam = d["pct"].to_numpy(float), d["S"].to_numpy(float), d["family"].to_numpy()
    o = fam == "OTHER"
    print(f"OTHER: {int(o.sum())} compounds, RETAINED {int((o & ret).sum())}, LOST {int((o & ~ret).sum())}")
    po, ro, so = pct[o], ret[o], S[o]
    print(f"\nDescriptive: Spearman(percentile, S) in OTHER {spearmanr(po, so)[0]:+.3f}")
    print(f"   median S: OTHER RETAINED {np.median(so[ro]):.3f}, OTHER LOST {np.median(so[~ro]):.3f}")
    am = np.isin(fam, ["ANILIDE", "UREA_CARB"])
    print(f"   median S: ANILIDE+UREA_CARB RETAINED {np.median(S[am & ret]):.3f}, LOST {np.median(S[am & ~ret]):.3f}")
    for st in ("DEV", "NONDEV"):
        m = (d["stratum"] == st).to_numpy() & o
        if (m & ret).sum() and (m & ~ret).sum():
            print(f"   OTHER, stratum {st}: median S RETAINED {np.median(S[m & ret]):.3f} (n {int((m & ret).sum())}), LOST {np.median(S[m & ~ret]):.3f} (n {int((m & ~ret).sum())})")
    pr = props(list(d.loc[o, "std"]))
    pr["ret"] = ro
    print("   medians in OTHER (RETAINED / LOST): " + "; ".join(f"{c} {pr.loc[pr['ret'], c].median():.2f} / {pr.loc[~pr['ret'], c].median():.2f}" for c in ("MW", "logP", "TPSA", "AroRings", "Fsp3", "HBD")))
    print("\nRetained OTHER compounds (percentile of C2, S):")
    for _, r in d[o & ret].sort_values("pct").iterrows():
        print(f"   {r['pct']:.3f}  S {r['S']:.2f}  {r['std']}")
    lab, _ = butina(list(d.loc[o, "std"]), 0.5)
    g0, kept = matched_gap(po, ro, so)
    raw = float(po[ro].mean() - po[~ro].mean())
    print(f"\nunmatched gap in OTHER {raw:+.3f}; matched on S (K {K}, caliper {CALIPER}): {g0:+.3f} with {kept} of {int(ro.sum())} retained kept")
    if kept < MIN_KEPT:
        print("READING: CANNOT BE RESOLVED (fewer than 10 retained kept)")
        return
    rng = np.random.default_rng(SEED)
    ucl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ucl}
    bs = []
    for _ in range(a.n_boot):
        idx = np.concatenate([mem[c] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        if ro[idx].sum() < 3 or (~ro[idx]).sum() < 3:
            continue
        v, kk = matched_gap(po[idx], ro[idx], so[idx])
        if kk >= 3 and not np.isnan(v):
            bs.append(v)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"MATCHED GAP {g0:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(bs)} usable resamples)")
    reading = "COVERAGE EXPLAINS" if g0 >= -0.09 else "PERSISTS" if (g0 <= -0.14 and hi < 0) else "PARTLY"
    print(f"READING (as declared): {reading}")
    (R / "e136_result.json").write_text(json.dumps(dict(reading=reading, matched_gap=g0, lo=float(lo), hi=float(hi), kept=kept, raw=raw), default=float))


if __name__ == "__main__":
    main()
