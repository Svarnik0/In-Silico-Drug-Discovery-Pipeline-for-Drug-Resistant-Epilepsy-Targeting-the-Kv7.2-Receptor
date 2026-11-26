#!/usr/bin/env python
"""
Targeted, DEV-ONLY substructure check on the HTS data (follow-up to explore_hts_features.py). No model is fitted; locked rows are never loaded.

Instead of hashed Morgan bits (collisions, unreadable fragments) it tests a FIXED list of chemically meaningful SMARTS patterns. The list is
declared in docs/experiment_log.md (E18) BEFORE the run and comes from two sources: (a) groups that showed up in the bit exploration
(thiocarbonyl, thiourea, thiazole, aryl halides, fewer N/O), (b) published Kv7 opener chemotypes (retigabine/flupirtine carbamate and
N-benzylaniline, ICA-27243-type chloropyridyl amide, acrylamide, fenamate/diarylamine+acid, celecoxib-like sulfonamide). Nothing else is tested.

For each pattern: positives and sampled negatives containing it, prevalence-reweighted hit rate, enrichment over the base rate with a
CLUSTER bootstrap 95% CI (resampling clusters, so analog series count once), number of distinct positive clusters, folds in which it is
enriched, split between positives that lose activity on W236L (pore-site dependent) and those that keep it, PAINS share, example structures.

"Supported" (thresholds fixed here, before the run): CI lower bound > 1 AND >= 5 positive clusters AND enriched in >= 4 of 5 dev folds.
With ~25 patterns tested, one or two false "supported" patterns would not be surprising; treat it as a shortlist, not proof.

Usage: python scripts/explore_hts_substructures.py [--n-boot 400]
Outputs (reports/hts_explore/): targeted_substructures.csv, targeted_examples.csv, example_<pattern>.png for supported patterns.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from scipy.stats import fisher_exact

from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
SEED = 2026

PATTERNS = {  # name: (SMARTS, why it is on the list)
    "thiocarbonyl_any": ("[#6]=[SX1]", "enriched bits C=S"),
    "thiourea": ("[NX3][CX3](=[SX1])[NX3]", "enriched bit NC(N)=S"),
    "thioamide": ("[#6][CX3](=[SX1])[NX3]", "thiocarbonyl without the urea N"),
    "thiazole": ("c1cscn1", "enriched bits cnccs / cc(n)S"),
    "aminothiazole": ("[NX3]c1nccs1", "common thiazole subtype"),
    "thiadiazole_134": ("c1nncs1", "S-heteroaromatic, enriched bits"),
    "anilide": ("c[NX3H1][CX3](=O)[#6]", "aryl amide linker (6-ring + 5/6-ring + short linker chemotype)"),
    "aryl_urea": ("c[NX3H1][CX3](=O)[NX3]", "urea relatives of retigabine-type carbamates"),
    "carbamate": ("[NX3][CX3](=O)O[#6]", "retigabine / flupirtine"),
    "benzylaniline": ("c[CH2][NX3H1]c", "retigabine core"),
    "chloropyridyl_amide": ("Clc1ccc([NX3H1]C(=O)c)cn1", "ICA-27243 type"),
    "cinnamamide": ("c[CH]=[CH]C(=O)[NX3]", "(S)-1 / BMS-204352-type acrylamides"),
    "diarylamine": ("c[NX3H1]c", "fenamates / diclofenac / NH29"),
    "carboxylic_acid": ("[CX3](=O)[OX2H1]", "fenamate-type acids"),
    "sulfonamide": ("[#6]S(=O)(=O)[NX3]", "celecoxib-like / common library group"),
    "sulfone": ("[#6]S(=O)(=O)[#6]", "top difference in the W236L split"),
    "aryl_chloride": ("cCl", "enriched bit cCl"),
    "aryl_bromide": ("cBr", "enriched bits with Br"),
    "aryl_fluoride": ("cF", "common opener substituent"),
    "trifluoromethyl": ("C(F)(F)F", "common opener substituent"),
    "nitrile": ("C#N", "polar small group"),
    "nitro": ("[N+](=O)[O-]", "polar small group"),
    "ether": ("[#6][OX2][#6]", "fr_ether lower in positives"),
    "alcohol": ("[CX4][OX2H1]", "O-rich groups depleted"),
    "primary_amine": ("[NX3H2][CX4]", "basic polar group"),
}
MIN_CLUSTERS, MIN_FOLDS = 5, 4


def hit_rate(a, wb):
    return a / (a + wb) if (a + wb) > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=400)
    args = ap.parse_args()
    ensure_directories()
    out = DIRS["reports"] / "hts_explore"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    dev = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    dev = dev[dev["split"] == "dev"].reset_index(drop=True)
    y, folds = dev["label"].to_numpy(), dev["dev_fold"].to_numpy().astype(int)
    w = np.where(y == 1, 1.0, dev["weight"].to_numpy())
    w236 = dev["conf_2558"].to_numpy()
    pains = dev["pains"].to_numpy() == 1
    print(f"Dev rows: {len(dev)} ({int(y.sum())} positives); locked rows not loaded; no model fitted; {len(PATTERNS)} pre-declared patterns.")
    mols = [Chem.MolFromSmiles(s) for s in dev["smiles_std"]]

    codes, uniq = pd.factorize(dev["cluster"].to_numpy())
    nC = len(uniq)
    P_c = np.bincount(codes, weights=(y == 1).astype(float), minlength=nC)
    W_c = np.bincount(codes, weights=np.where(y == 0, w, 0.0), minlength=nC)
    draws = rng.multinomial(nC, np.full(nC, 1.0 / nC), size=args.n_boot).astype(np.float32)
    PP, WW = draws @ P_c, draws @ W_c
    base_boot = PP / (PP + WW)
    P, W = float(y.sum()), float(w[y == 0].sum())
    base = P / (P + W)
    print(f"Base hit rate (reweighted): {base:.3%}")

    rows, examples, supported = [], [], []
    for name, (smarts, why) in PATTERNS.items():
        q = Chem.MolFromSmarts(smarts)
        has = np.array([m.HasSubstructMatch(q) for m in mols])
        a, wb = int(has[y == 1].sum()), float(w[has & (y == 0)].sum())
        n_neg = int(has[y == 0].sum())
        if a == 0:
            rows.append({"pattern": name, "smarts": smarts, "why": why, "positives_with": 0, "negatives_with": n_neg})
            continue
        a_c = np.bincount(codes[has & (y == 1)], minlength=nC).astype(float)
        b_c = np.bincount(codes[has & (y == 0)], weights=w[has & (y == 0)], minlength=nC)
        A, B_ = draws @ a_c, draws @ b_c
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_boot = (A / (A + B_)) / base_boot
        ratio_boot = ratio_boot[np.isfinite(ratio_boot)]
        lo, hi = np.percentile(ratio_boot, [2.5, 97.5]) if len(ratio_boot) else (np.nan, np.nan)
        enrich = hit_rate(a, wb) / base
        clusters_pos = int(len(set(dev["cluster"].to_numpy()[has & (y == 1)])))
        fold_enriched = 0
        for f in range(5):
            m = folds == f
            af, wbf = int((has & (y == 1) & m).sum()), float(w[has & (y == 0) & m].sum())
            Pf, Wf = float((y == 1)[m].sum()), float(w[(y == 0) & m].sum())
            if af > 0 and hit_rate(af, wbf) / (Pf / (Pf + Wf)) > 1:
                fold_enriched += 1
        pw = has & (y == 1)
        n_in, n_ac = int((pw & (w236 == "inactive")).sum()), int((pw & (w236 == "active")).sum())
        n_in_o, n_ac_o = int(((y == 1) & ~has & (w236 == "inactive")).sum()), int(((y == 1) & ~has & (w236 == "active")).sum())
        p_w = fisher_exact([[n_in, n_ac], [n_in_o, n_ac_o]])[1] if (n_in + n_ac) > 0 and (n_in_o + n_ac_o) > 0 else np.nan
        ok = bool(lo > 1 and clusters_pos >= MIN_CLUSTERS and fold_enriched >= MIN_FOLDS)
        rows.append({"pattern": name, "smarts": smarts, "why": why, "positives_with": a, "negatives_with": n_neg, "weighted_hit_rate": hit_rate(a, wb),
                     "enrichment": enrich, "ci_low": lo, "ci_high": hi, "positive_clusters": clusters_pos, "folds_enriched_of_5": fold_enriched,
                     "W236L_inactive_share_in_pattern": n_in / (n_in + n_ac) if (n_in + n_ac) else np.nan,
                     "W236L_inactive_share_other_positives": n_in_o / (n_in_o + n_ac_o) if (n_in_o + n_ac_o) else np.nan, "p_W236L_split": p_w,
                     "pains_share_of_pattern_positives": float(pains[pw].mean()), "supported": ok})
        idx = np.where(pw)[0]
        for i in rng.choice(idx, size=min(8, len(idx)), replace=False):
            examples.append({"pattern": name, "cid": dev["cid"][i], "w236": w236[i], "smiles": dev["smiles_std"][i]})
        if ok:
            supported.append(name)
            try:
                chosen = [dev["smiles_std"][i] for i in rng.choice(idx, size=min(8, len(idx)), replace=False)]
                img = Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in chosen], molsPerRow=4, subImgSize=(300, 240), legends=[""] * len(chosen))
                img.save(str(out / f"example_{name}.png"))
            except Exception as error:  # noqa: BLE001
                print(f"  (could not draw {name}: {error})")

    table = pd.DataFrame(rows)
    table.to_csv(out / "targeted_substructures.csv", index=False)
    pd.DataFrame(examples).to_csv(out / "targeted_examples.csv", index=False)
    show = ["pattern", "positives_with", "negatives_with", "weighted_hit_rate", "enrichment", "ci_low", "ci_high", "positive_clusters", "folds_enriched_of_5", "supported"]
    print("\n=== TARGETED SUBSTRUCTURES (cluster-bootstrap 95% CI of the enrichment over the base rate) ===")
    print(table.sort_values("enrichment", ascending=False)[show].round(3).to_string(index=False))
    print("\n=== W236L split among positives (share that LOSES activity on the mutant; overall about 90%) ===")
    wt = table.dropna(subset=["W236L_inactive_share_in_pattern"]).sort_values("p_W236L_split")
    print(wt[["pattern", "positives_with", "W236L_inactive_share_in_pattern", "W236L_inactive_share_other_positives", "p_W236L_split", "pains_share_of_pattern_positives"]].round(3).head(12).to_string(index=False))
    print(f"\nSupported by the pre-declared rule (CI lower > 1, >= {MIN_CLUSTERS} positive clusters, enriched in >= {MIN_FOLDS} of 5 folds): {supported or 'none'}")
    print("Reminder: descriptive and dev-only. A pattern chosen from this is a fork (declare it first) and, because it was found on the same data, cannot be validated on it.")


if __name__ == "__main__":
    main()
