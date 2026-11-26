#!/usr/bin/env python
"""
Descriptive feature exploration on the HTS DEV rows only (split == 'dev'). Locked rows are never loaded. NO models are fitted.

Purpose: understand what separates confirmed openers from inactives, and whether that is chemistry or assay behaviour, before any
feature is added to a model. Anything you pick from this output is a fork: declare it in docs/experiment_log.md first.

Sections (all written to reports/hts_explore/):
  1 descriptors  AUC of every RDKit descriptor (positives vs negatives): pooled, per dev fold, direction consistency across folds, and the AUC
                 when only ONE random positive per cluster is kept (so large analog series cannot drive the result).
  2 properties   medians of the classic properties for negatives, all positives, W236L-inactive and W236L-active positives, and PAINS rates.
  3 substructures Morgan bits (radius <= 2): enrichment in positives, Fisher test (Benjamini-Hochberg q), number of distinct positive clusters
                 containing the bit, fold consistency, and an example fragment. Bits seen in fewer than 5 clusters are not listed (series artefacts).
  4 chemotypes   generic Murcko scaffolds with >= 3 positives: reweighted hit rate vs the 0.26% base rate.
  5 mechanism    descriptors that differ between W236L-active and W236L-inactive positives (n = 49 vs 422: hypothesis generation only).
Usage: python scripts/explore_hts_features.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import fisher_exact, rankdata

from common import DIRS, ensure_directories
from train_hts_models import DESC_NAMES, compute_features

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
SEED = 2026
MIN_BIT_POS, MIN_BIT_CLUSTERS = 8, 5


def auc_fast(y, x):
    ok = np.isfinite(x)
    y, x = y[ok], x[ok]
    n1, n0 = int(y.sum()), int((y == 0).sum())
    if n1 < 5 or n0 < 5 or np.ptp(x) == 0:
        return np.nan
    r = rankdata(x)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate((p[order] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def fragment(mol, bit):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    gen.GetFingerprint(mol, additionalOutput=ao)
    info = ao.GetBitInfoMap().get(int(bit))
    if not info:
        return ""
    atom, radius = info[0]
    if radius == 0:
        return mol.GetAtomWithIdx(atom).GetSymbol()
    env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom)
    amap = {}
    sub = Chem.PathToSubmol(mol, env, atomMap=amap)
    return Chem.MolToSmiles(sub)


def main():
    ensure_directories()
    out = DIRS["reports"] / "hts_explore"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    dev = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    dev = dev[dev["split"] == "dev"].reset_index(drop=True)
    y, folds = dev["label"].to_numpy(), dev["dev_fold"].to_numpy().astype(int)
    w = np.where(y == 1, 1.0, dev["weight"].to_numpy())
    print(f"Dev rows: {len(dev)} ({int(y.sum())} positives, {int((y == 0).sum())} negatives); locked rows not loaded; no model is fitted.")

    cache = DIRS["processed"] / "hts_features_dev.npz"
    if cache.exists() and (np.load(cache, allow_pickle=True)["cid"] == dev["cid"].to_numpy()).all():
        z = np.load(cache, allow_pickle=True)
        counts, desc = z["counts"], z["desc"]
    else:
        print("Computing features (several minutes)...")
        counts, desc = compute_features(list(dev["smiles_std"]), 4)
        np.savez_compressed(cache, cid=dev["cid"].to_numpy(), counts=counts, desc=desc)
    desc = np.where(np.isfinite(desc), desc, np.nan).astype(float)

    # ------------------------------------------------------------ 1 descriptors
    pos_idx = np.where(y == 1)[0]
    clusters = dev["cluster"].to_numpy()
    reps = []
    for _ in range(20):
        pick = pd.Series(pos_idx).groupby(clusters[pos_idx]).apply(lambda s: rng.choice(s.to_numpy()))
        reps.append(np.r_[pick.to_numpy(), np.where(y == 0)[0]])
    rows = []
    for j, name in enumerate(DESC_NAMES):
        x = desc[:, j]
        pooled = auc_fast(y, x)
        if np.isnan(pooled):
            continue
        per_fold = [auc_fast(y[folds == f], x[folds == f]) for f in range(5)]
        direction = 1 if pooled >= 0.5 else -1
        consistent = int(sum(direction * (a - 0.5) > 0 for a in per_fold if np.isfinite(a)))
        one = np.nanmean([auc_fast(y[r], x[r]) for r in reps])
        rows.append({"descriptor": name, "auc_pooled": pooled, "direction": "higher in positives" if direction > 0 else "lower in positives",
                     "folds_consistent_of_5": consistent, "auc_fold_min": np.nanmin(per_fold), "auc_fold_max": np.nanmax(per_fold),
                     "auc_one_positive_per_cluster": one, "missing_share": float(np.isnan(x).mean())})
    d = pd.DataFrame(rows)
    d["strength"] = (d["auc_pooled"] - 0.5).abs()
    d = d.sort_values("strength", ascending=False).drop(columns="strength")
    d.to_csv(out / "descriptors.csv", index=False)
    print("\n=== 1 DESCRIPTORS: top 20 by |AUC - 0.5| (positives vs negatives, dev) ===")
    print(d.head(20).round(3).to_string(index=False))
    robust = d[(d.folds_consistent_of_5 >= 4) & ((d.auc_one_positive_per_cluster - 0.5).abs() >= 0.05) & ((d.auc_pooled - 0.5).abs() >= 0.05)]
    print(f"\nDescriptors with |AUC-0.5| >= 0.05, same direction in >= 4 of 5 folds, and still >= 0.05 with one positive per cluster: {len(robust)}")

    # ------------------------------------------------------------ 2 properties
    props = {"MolWt": "MolWt", "MolLogP": "MolLogP", "TPSA": "TPSA", "NumHDonors": "NumHDonors", "NumHAcceptors": "NumHAcceptors",
             "NumRotatableBonds": "NumRotatableBonds", "NumAromaticRings": "NumAromaticRings", "FractionCSP3": "FractionCSP3", "HeavyAtomCount": "HeavyAtomCount"}
    w236 = dev["conf_2558"].to_numpy()
    groups = {"negatives": y == 0, "positives (all)": y == 1, "pos W236L-inactive": (y == 1) & (w236 == "inactive"), "pos W236L-active": (y == 1) & (w236 == "active")}
    groups = {g: m for g, m in groups.items() if m.sum() >= 5 or g in ("negatives", "positives (all)")}
    table = pd.DataFrame({g: {p: float(np.nanmedian(desc[m, DESC_NAMES.index(c)])) if m.sum() else np.nan for p, c in props.items()} for g, m in groups.items()})
    table.loc["n"] = [int(m.sum()) for m in groups.values()]
    table.loc["PAINS rate"] = [float(dev["pains"].to_numpy()[m].mean()) for m in groups.values()]
    table.to_csv(out / "properties.csv")
    print("\n=== 2 PROPERTY MEDIANS ===")
    print(table.round(2).to_string())
    top_logp = desc[:, DESC_NAMES.index("MolLogP")] >= np.nanpercentile(desc[y == 0, DESC_NAMES.index("MolLogP")], 90)
    print(f"Share with logP above the negatives' 90th percentile: positives {top_logp[y == 1].mean():.1%}, negatives {top_logp[y == 0].mean():.1%} (large gaps suggest lipophilicity / assay behaviour)")

    # ------------------------------------------------------------ 3 substructures
    present = counts > 0
    P, N = int((y == 1).sum()), int((y == 0).sum())
    a = present[y == 1].sum(axis=0)
    b = present[y == 0].sum(axis=0)
    cl_count = np.array([len(set(clusters[pos_idx][present[pos_idx, j]])) for j in range(present.shape[1])])
    bits = [j for j in range(present.shape[1]) if a[j] >= MIN_BIT_POS and cl_count[j] >= MIN_BIT_CLUSTERS]
    recs = []
    for j in bits:
        p = fisher_exact([[a[j], P - a[j]], [b[j], N - b[j]]])[1]
        per_fold_enr = [((present[(y == 1) & (folds == f), j].mean() + 1e-9) / (present[(y == 0) & (folds == f), j].mean() + 1e-9)) for f in range(5)]
        wneg = b[j] * (dev["weight"].to_numpy()[y == 0].mean())
        recs.append({"bit": j, "positives_with": int(a[j]), "negatives_with": int(b[j]), "enrichment": (a[j] / P) / (b[j] / N if b[j] else 1e-9),
                     "positive_clusters": int(cl_count[j]), "weighted_hit_rate": a[j] / (a[j] + wneg), "p": p, "folds_enriched_of_5": int(sum(e > 1 for e in per_fold_enr))})
    s = pd.DataFrame(recs)
    s["q"] = bh(s["p"].to_numpy())
    s = s.sort_values(["q", "enrichment"], ascending=[True, False])
    pos_mols = {i: Chem.MolFromSmiles(dev["smiles_std"][i]) for i in pos_idx}
    examples = []
    for j in s["bit"]:
        frag, mol_smiles = "", ""
        for i in pos_idx[present[pos_idx, j]][:5]:
            frag = fragment(pos_mols[i], j)
            if frag:
                mol_smiles = dev["smiles_std"][i]
                break
        examples.append((frag, mol_smiles))
    s["fragment"], s["example_positive"] = [e[0] for e in examples], [e[1] for e in examples]
    s.to_csv(out / "substructures.csv", index=False)
    show = ["bit", "positives_with", "negatives_with", "enrichment", "positive_clusters", "weighted_hit_rate", "q", "folds_enriched_of_5", "fragment"]
    print(f"\n=== 3 SUBSTRUCTURES (Morgan bits in >= {MIN_BIT_POS} positives and >= {MIN_BIT_CLUSTERS} positive clusters; {len(s)} tested) ===")
    print("Most enriched in positives:")
    print(s[s.enrichment > 1].head(20)[show].round(4).to_string(index=False))
    print("Most depleted in positives:")
    print(s[s.enrichment < 1].sort_values(["q", "enrichment"]).head(10)[show].round(4).to_string(index=False))

    # ------------------------------------------------------------ 4 chemotypes
    scaf = []
    for sm in dev["smiles_std"]:
        try:
            scaf.append(Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(sm)))))
        except Exception:  # noqa: BLE001
            scaf.append("")
    dev["scaffold"] = scaf
    g = dev.assign(wt=w).groupby("scaffold").apply(lambda t: pd.Series({"positives": int(t.label.sum()), "negatives_sampled": int((t.label == 0).sum()),
                                                                           "weighted_hit_rate": t.label.sum() / t.wt.sum(), "clusters": t.loc[t.label == 1, "cluster"].nunique()}))
    g = g[(g.positives >= 3) & (g.index != "")].sort_values("weighted_hit_rate", ascending=False)
    g.to_csv(out / "chemotypes.csv")
    base = P / w.sum()
    print(f"\n=== 4 CHEMOTYPES: generic scaffolds with >= 3 positives (base rate {base:.3%}); {len(g)} scaffolds ===")
    print(g.head(15).round(4).to_string())

    # ------------------------------------------------------------ 5 mechanism (W236L)
    pa, pi = (y == 1) & (w236 == "active"), (y == 1) & (w236 == "inactive")
    if pa.sum() < 10 or pi.sum() < 10:
        print(f"\n=== 5 W236L comparison skipped: too few positives in a group (active {int(pa.sum())}, inactive {int(pi.sum())}; need >= 10 each). "
              "Check that conf_2558 is filled in hts_split.csv. ===")
    else:
        both = np.where(pa | pi)[0]
        yy = pa[both].astype(int)
        rows = []
        for j, name in enumerate(DESC_NAMES):
            v = auc_fast(yy, desc[both, j])
            if np.isfinite(v):
                rows.append({"descriptor": name, "auc_Wactive_vs_Winactive": v})
        m = pd.DataFrame(rows)
        m["strength"] = (m.auc_Wactive_vs_Winactive - 0.5).abs()
        m = m.sort_values("strength", ascending=False).drop(columns="strength")
        m.to_csv(out / "w236_difference.csv", index=False)
        print(f"\n=== 5 W236L-active (n={int(pa.sum())}) vs W236L-inactive (n={int(pi.sum())}) positives: top descriptors (hypothesis generation only) ===")
        print(m.head(10).round(3).to_string(index=False))

    print("\nSaved CSV files to reports/hts_explore/. Reminder: nothing here is a validated feature. Any feature you take from it is a fork: declare it in docs/experiment_log.md before it enters a model.")


if __name__ == "__main__":
    main()
