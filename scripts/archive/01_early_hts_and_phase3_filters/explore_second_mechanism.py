#!/usr/bin/env python
"""
DEV-ONLY test of the "second mechanism class" hypothesis (docs/experiment_log.md E20, declared BEFORE running). Replaces combine_and_site_models.py.

Hypothesis: HTS positives that KEEP activity on the retigabine-insensitive W236L channel (conf_2558 == 'active', group K, 49 on dev) are a chemically
distinct class, different from the positives that LOSE activity on W236L (conf_2558 == 'inactive', group P, 422 on dev, probably pore-site dependent).
Caveat built into the design: "inactive on W236L" can also mean a thallium-flux artefact that patch clamp does not reproduce, so P is not proof of
pore binding. This script can only say whether K looks like a coherent, separable class, not what its mechanism is.
Locked rows are never loaded. No claim about K can be validated on this HTS set; if the hypothesis survives, E20 allows ONE confirmation on the locked
rows (33 K positives) with the rules below frozen first.

Each analysis is run twice: all of K, and K without its largest cluster (a single analog series, e.g. the thiadiazoles, must not carry the result).
  R1 descriptors   >= 3 of 9 declared descriptors (TPSA, NumHAcceptors, MolWt, MolLogP, NOCount, fr_sulfone, HeavyAtomCount, NumRotatableBonds,
                   NumAromaticRings) have a cluster-bootstrap 95% CI for AUC(K vs P) that excludes 0.5
                   AND |AUC - 0.5| >= 0.1 (so a nearly constant, tie-dominated descriptor cannot pass on a narrow interval)
  R2 coherence     K compounds are closer to OTHER-cluster K compounds than to size-matched random subsets of P (empirical p < 0.05, 500 draws)
  R3 separability  a regularised logistic regression on the 217 RDKit descriptors, grouped 5-fold CV by cluster, gives K vs P out-of-fold AUC with
                   cluster-bootstrap CI lower bound > 0.5
  "Second class supported on dev" needs R1, R2 and R3 to pass in BOTH runs. Anything less is reported as not supported or inconclusive (n is small).
Reactive-group / artefact check (section 9, declared in E21 before it was run): 18 hand-written electrophile / reactive SMARTS plus the RDKit Brenk and
NIH filter catalogs, tested over ALL dev rows. Reported: hit rate and cluster-bootstrap enrichment of flagged compounds, the share of positives flagged
vs reweighted negatives, K vs P, which alerts flag the largest K cluster, the most enriched catalog alerts, and C2's out-of-fold AUC on alert-free
subsets. Fixed reading: (a) "positives are enriched in reactive chemistry" if the custom-set enrichment is >= 1.5 with CI lower bound > 1;
(b) "C2 leans on alerts" if its AUC drops by >= 0.05 on the alert-free subset. Descriptive; no model is changed by it.
AID 2603 (PubChem scoring text): active = potentiation of the KCNQ2 current at -35 mV at ANY tested concentration, inactive = no potentiation; score 100/0.
That is an electrophysiology readout, orthogonal to thallium flux, but the text does not say which channel (wild type or W236L) was recorded: check the AID header.
AID 2603 mini-test (section 10, declared in E22 before it was run): among dev positives tested in AID 2603, do the models rank electrophysiology-ACTIVE
compounds above electrophysiology-INACTIVE ones (cluster-bootstrap AUC for C2, D15 and NN, with and without the largest K cluster)? n is about 34 and the set
is selected, so this is a hint only; "hint supported" = C2 CI lower bound > 0.5 in both runs. It validates nothing.
Also reported (descriptive): cluster structure of K, pre-declared SMARTS shares in K vs P with cluster-bootstrap CIs, AID 2603 membership, PAINS,
and whether a dedicated model trained on K positives beats C2 on K (needs reports/hts_dev_oof_scores.csv; --skip-model to omit).
Usage: python scripts/explore_second_mechanism.py [--n-boot 500] [--skip-model]
Outputs: reports/hts_explore/second_class_*.csv and example_second_class.png
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Draw
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chem_utils import FROZEN_DESCRIPTORS, descriptor_table
from common import DIRS, ensure_directories
from explore_hts_substructures import PATTERNS
from metrics import roc_auc
from stats_utils import auc_ci, paired_ci
from train_hts_models import DESC_NAMES, Models, bit_fps

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
SEED = 2026
DECLARED = ["TPSA", "NumHAcceptors", "MolWt", "MolLogP", "NOCount", "fr_sulfone", "HeavyAtomCount", "NumRotatableBonds", "NumAromaticRings"]
DEFAULT_C2 = {"lr": 0.05, "leaves": 15, "iters": 300}
REACTIVE = {  # declared in E21 before the run
    "heteroaryl_sulfone_SNAr": "[#6]S(=O)(=O)c(:n)",
    "halo_diazine": "[Cl,Br,F]c(:n):n",
    "michael_acceptor": "[CX3]=[CX3][CX3]=[OX1]",
    "vinyl_sulfone": "C=C[SX4](=O)(=O)",
    "cyanoacrylate": "C=C(C#N)",
    "nitroalkene": "C=C[N+](=O)[O-]",
    "maleimide": "O=C1C=CC(=O)N1",
    "quinone_like": "[#8]=[#6]1[#6]=[#6][#6](=[#7,#8])[#6]=[#6]1",
    "alpha_haloketone": "[CX4]([Cl,Br,I])[CX3]=O",
    "alkyl_halide": "[CH2][Br,I]",
    "isothiocyanate": "N=C=S",
    "aldehyde": "[CX3H1](=O)[#6]",
    "acyl_halide": "C(=O)[Cl,Br,F]",
    "sulfonyl_halide": "S(=O)(=O)[Cl,F]",
    "epoxide_aziridine": "C1[O,N]C1",
    "thiol": "[SX2H]",
    "disulfide": "[SX2][SX2]",
    "sulfonate_ester": "[#6]S(=O)(=O)O[#6,#7]",
}


def fold_rank(scores, folds):
    out = np.zeros(len(scores))
    for f in np.unique(folds):
        i = np.where(folds == f)[0]
        out[i] = rankdata(scores[i]) / len(i)
    return out


def reactive_check(dev, y, w, clusters, folds, K, P, largest, oof, n_boot, rng, out):
    """Section 9: reactive-group / artefact check over all dev rows (descriptive)."""
    mols = [Chem.MolFromSmiles(s) for s in dev["smiles_std"]]
    custom = {n: Chem.MolFromSmarts(sm) for n, sm in REACTIVE.items()}
    flags = {n: np.array([m.HasSubstructMatch(q) for m in mols]) for n, q in custom.items()}
    any_custom = np.any(np.vstack(list(flags.values())), axis=0)
    cats = {}
    for label, which in (("BRENK", FilterCatalogParams.FilterCatalogs.BRENK), ("NIH", FilterCatalogParams.FilterCatalogs.NIH)):
        params = FilterCatalogParams()
        params.AddCatalog(which)
        cats[label] = FilterCatalog(params)
    cat_any = {k: np.zeros(len(mols), bool) for k in cats}
    desc_pos, desc_neg = {}, {}
    for i, m in enumerate(mols):
        for k, cat in cats.items():
            matches = cat.GetMatches(m)
            if matches:
                cat_any[k][i] = True
                for d in {mm.GetDescription() for mm in matches}:
                    key = (k, d)
                    (desc_pos if y[i] == 1 else desc_neg)[key] = (desc_pos if y[i] == 1 else desc_neg).get(key, 0.0) + (1.0 if y[i] == 1 else w[i])
    pains = dev["pains"].to_numpy() == 1
    any_alert = any_custom | cat_any["BRENK"] | cat_any["NIH"]

    codes, uniq = pd.factorize(clusters)
    nC = len(uniq)
    P_c = np.bincount(codes, weights=(y == 1).astype(float), minlength=nC)
    W_c = np.bincount(codes, weights=np.where(y == 0, w, 0.0), minlength=nC)
    draws = rng.multinomial(nC, np.full(nC, 1.0 / nC), size=min(n_boot, 500)).astype(np.float32)
    PP, WW = draws @ P_c, draws @ W_c
    base_boot = PP / (PP + WW)
    base = (y == 1).sum() / ((y == 1).sum() + w[y == 0].sum())

    def enrichment(has):
        a, wb = int(has[y == 1].sum()), float(w[has & (y == 0)].sum())
        if a == 0:
            return a, int(has[y == 0].sum()), np.nan, np.nan, np.nan
        a_c = np.bincount(codes[has & (y == 1)], minlength=nC).astype(float)
        b_c = np.bincount(codes[has & (y == 0)], weights=w[has & (y == 0)], minlength=nC)
        A, B_ = draws @ a_c, draws @ b_c
        with np.errstate(divide="ignore", invalid="ignore"):
            rb = (A / (A + B_)) / base_boot
        rb = rb[np.isfinite(rb)]
        lo, hi = np.percentile(rb, [2.5, 97.5]) if len(rb) else (np.nan, np.nan)
        return a, int(has[y == 0].sum()), (a / (a + wb)) / base, lo, hi

    rows = []
    for name, has in list(flags.items()) + [("ANY_custom_reactive", any_custom), ("Brenk_any", cat_any["BRENK"]), ("NIH_any", cat_any["NIH"]), ("PAINS", pains), ("ANY_alert", any_alert)]:
        a, nneg, enr, lo, hi = enrichment(has)
        rows.append({"alert": name, "positives_with": a, "negatives_with": nneg, "enrichment": enr, "ci_low": lo, "ci_high": hi,
                     "K_with": int((has & K).sum()), "P_with": int((has & P).sum()), "K_share": float((has & K).sum() / max(K.sum(), 1)), "P_share": float((has & P).sum() / max(P.sum(), 1))})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "reactive_alerts.csv", index=False)
    print("\n=== 9 REACTIVE-GROUP / ARTEFACT CHECK (all dev rows; enrichment of the hit rate over the base rate, cluster-bootstrap 95% CI) ===")
    print(tab.sort_values("enrichment", ascending=False).round(3).to_string(index=False))

    # share of positives vs reweighted negatives flagged
    neg_share = float(w[any_custom & (y == 0)].sum() / w[y == 0].sum())
    print(f"\nFlagged by the custom reactive set: {any_custom[y == 1].mean():.1%} of positives vs {neg_share:.1%} of negatives (reweighted)")
    row = tab[tab.alert == "ANY_custom_reactive"].iloc[0]
    reading_a = bool(row.ci_low > 1 and row.enrichment >= 1.5)
    print(f"(a) positives enriched in reactive chemistry (enrichment >= 1.5 and CI lower > 1): {'YES' if reading_a else 'NO'}")

    # K vs P and the largest K cluster
    big = (clusters == largest) & (y == 1)
    print(f"Custom reactive alerts: K {any_custom[K].mean():.1%}, P {any_custom[P].mean():.1%}; largest K cluster ({int(big.sum())} compounds): {any_custom[big].mean():.1%}")
    cnt = {n: int((f & big).sum()) for n, f in flags.items() if (f & big).sum()}
    print(f"Alerts matching the largest K cluster: {cnt or 'none'}")

    # AID 2603: electrophysiology-confirmed positives
    e = dev["conf_2603"].to_numpy()
    for lab in ("active", "inactive"):
        m = (y == 1) & (e == lab)
        if m.sum():
            print(f"AID 2603 {lab} positives (n={int(m.sum())}): custom reactive alert {any_custom[m].mean():.1%}, any alert {any_alert[m].mean():.1%}")

    # catalog alerts most enriched in positives
    arows = []
    wneg_total = float(w[y == 0].sum())
    for key in desc_pos:
        if desc_pos[key] >= 8:
            a, b = desc_pos[key], desc_neg.get(key, 0.0)
            arows.append({"catalog": key[0], "alert": key[1], "positives_with": int(a), "weighted_hit_rate": a / (a + b), "enrichment": (a / (a + b)) / base})
    if arows:
        ar = pd.DataFrame(arows).sort_values("enrichment", ascending=False)
        ar.to_csv(out / "reactive_catalog_alerts.csv", index=False)
        print("\nBrenk / NIH alerts with >= 8 positives, most enriched (descriptive, no CI):")
        print(ar.head(10).round(3).to_string(index=False))

    # does C2 lean on alerts?
    if oof is not None:
        rk = fold_rank(oof["score_C2"].to_numpy(), folds)
        auc_all = roc_auc(y, rk)
        print("\nC2 out-of-fold pooled AUC on alert-free subsets (does it lean on reactive chemistry?):")
        print(f"  all compounds {auc_all:.3f}")
        reading_b = False
        for label, free in (("no custom reactive alert", ~any_custom), ("no custom, Brenk or NIH alert", ~any_alert)):
            a_ = roc_auc(y[free], rk[free])
            reading_b |= (auc_all - a_) >= 0.05
            print(f"  {label}: {a_:.3f} (n positives {int(y[free].sum())})")
        print(f"(b) C2 leans on alerts (AUC drop >= 0.05): {'YES' if reading_b else 'NO'}")
    print("Reading: an alert is a warning, not proof of artefact; many true openers carry alerts. This check cannot separate reactive from genuine activity.")


def aid2603_test(dev, y, clusters, folds, oof, largest, n_boot, rng):
    """Section 10: do model scores separate 2603-active from 2603-inactive positives? (hint only)"""
    e = dev["conf_2603"].to_numpy()
    base_mask = (y == 1) & np.isin(e, ["active", "inactive"])
    print("\n=== 10 AID 2603 MINI-TEST: electrophysiology-active vs -inactive positives (hint only) ===")
    if oof is None:
        print("  hts_dev_oof_scores.csv missing or misaligned; skipped.")
        return
    print(f"  tested positives on dev: {int((base_mask & (e == 'active')).sum())} active, {int((base_mask & (e == 'inactive')).sum())} inactive")
    ranks = {k: fold_rank(oof[f"score_{k}"].to_numpy(), folds) for k in ("C2", "D15", "NN") if f"score_{k}" in oof}
    hints = []
    for tag, mask in (("all tested", base_mask), ("without the largest K cluster", base_mask & (clusters != largest))):
        ya = (e[mask] == "active").astype(int)
        if ya.sum() < 5 or (1 - ya).sum() < 5:
            print(f"  [{tag}] fewer than 5 compounds in a group; skipped.")
            continue
        print(f"  [{tag}] {int(ya.sum())} active vs {int((1 - ya).sum())} inactive, {len(set(clusters[mask]))} clusters")
        for k, r in ranks.items():
            auc, ci, _ = auc_ci(ya, r[mask], clusters[mask], n_boot, rng)
            print(f"     {k}: AUC {auc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]   median fold-rank percentile: active {np.median(r[mask][ya == 1]):.2f}, inactive {np.median(r[mask][ya == 0]):.2f}")
            if k == "C2":
                hints.append(bool(np.isfinite(ci[0]) and ci[0] > 0.5))
    print(f"  Hint supported (C2 CI lower > 0.5 in both runs): {'YES' if len(hints) == 2 and all(hints) else 'NO / INCONCLUSIVE'}")
    print("  Reading: with about 30 compounds from a selected set this can only suggest, not show, that the model prefers electrophysiology-confirmed openers.")


def analyse(tag, rows, yk, desc, d15, clusters, fps, nboot, rng):
    """rows: indices of K and P compounds; yk: 1 for K, 0 for P (aligned with rows)."""
    cl = clusters[rows]
    res = {"tag": tag, "n_K": int(yk.sum()), "n_P": int((yk == 0).sum()), "clusters_K": int(len(set(cl[yk == 1])))}
    # R1 descriptors
    drows, hits = [], 0
    for name in DECLARED:
        x = desc[rows, DESC_NAMES.index(name)]
        auc, ci, _ = auc_ci(yk, np.nan_to_num(x, nan=np.nanmedian(x)), cl, nboot, rng)
        sig = bool(np.isfinite(ci[0]) and (ci[0] > 0.5 or ci[1] < 0.5) and abs(auc - 0.5) >= 0.1)
        hits += int(sig)
        drows.append({"run": tag, "descriptor": name, "auc_K_vs_P": auc, "ci_low": ci[0], "ci_high": ci[1], "excludes_0.5": sig,
                      "direction": "higher in K" if auc > 0.5 else "lower in K"})
    res["R1_hits"], res["R1_pass"] = hits, hits >= 3
    # R2 coherence
    kidx, pidx = np.where(yk == 1)[0], np.where(yk == 0)[0]
    sims = np.array([DataStructs.BulkTanimotoSimilarity(fps[rows[i]], [fps[rows[j]] for j in range(len(rows))]) for i in kidx])
    same = cl[kidx][:, None] == cl[None, :]
    sims = np.where(same, -1.0, sims)
    simK, simP = sims[:, kidx], sims[:, pidx]
    obs = float(np.mean(simK.max(axis=1)))
    nsub = max(1, len(kidx) - 1)
    null = np.array([simP[:, rng.choice(len(pidx), size=min(nsub, len(pidx)), replace=False)].max(axis=1).mean() for _ in range(500)])
    res.update({"coherence_K_to_K": obs, "coherence_K_to_P_subsets_mean": float(null.mean()), "R2_p": float((1 + (null >= obs).sum()) / 501)})
    res["R2_pass"] = bool(res["R2_p"] < 0.05)
    # R3 separability
    X = desc[rows]
    oof = np.zeros(len(rows))
    for tr, te in GroupKFold(5).split(X, yk, cl):
        if yk[tr].sum() < 3 or yk[te].sum() < 1:
            oof[te] = 0.0
            continue
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000))
        m.fit(X[tr], yk[tr])
        oof[te] = m.decision_function(X[te])
    auc, ci, _ = auc_ci(yk, oof, cl, nboot, rng)
    res.update({"R3_auc": auc, "R3_ci_low": ci[0], "R3_ci_high": ci[1], "R3_pass": bool(np.isfinite(ci[0]) and ci[0] > 0.5)})
    # same with the 15 frozen descriptors (descriptive)
    oof2 = np.zeros(len(rows))
    for tr, te in GroupKFold(5).split(d15[rows], yk, cl):
        if yk[tr].sum() < 3 or yk[te].sum() < 1:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000))
        m.fit(d15[rows][tr], yk[tr])
        oof2[te] = m.decision_function(d15[rows][te])
    res["D15_auc_descriptive"] = roc_auc(yk, oof2)
    res["all_pass"] = bool(res["R1_pass"] and res["R2_pass"] and res["R3_pass"])
    return res, drows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: smaller model")
    ap.add_argument("--skip-reactive", action="store_true", help="omit the reactive-group check (section 9)")
    args = ap.parse_args()
    ensure_directories()
    out = DIRS["reports"] / "hts_explore"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    dev = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    dev = dev[dev["split"] == "dev"].reset_index(drop=True)
    y, folds, clusters = dev["label"].to_numpy(), dev["dev_fold"].to_numpy().astype(int), dev["cluster"].to_numpy()
    w = np.where(y == 1, 1.0, dev["weight"].to_numpy())
    w236 = dev["conf_2558"].to_numpy()
    K, P = (y == 1) & (w236 == "active"), (y == 1) & (w236 == "inactive")
    print(f"Dev rows: {len(dev)}; locked rows not loaded. K (keep activity on W236L): {int(K.sum())}; P (lose activity): {int(P.sum())}; other positives: {int(((y == 1) & ~K & ~P).sum())}")
    if K.sum() < 15 or P.sum() < 50:
        raise SystemExit("Too few W236L-labelled positives. Check conf_2558 in hts_split.csv.")

    z = np.load(DIRS["processed"] / "hts_features_dev.npz", allow_pickle=True)
    if not (z["cid"] == dev["cid"].to_numpy()).all():
        raise SystemExit("Feature cache does not match the dev rows; rerun train_hts_models.py.")
    counts, desc = z["counts"], np.where(np.isfinite(z["desc"]), z["desc"], np.nan)
    fps = bit_fps(dev["smiles_std"])
    rows_all = np.where(K | P)[0]
    d15 = np.zeros((len(dev), len(FROZEN_DESCRIPTORS)))
    d15[rows_all] = descriptor_table(dev.loc[rows_all, "smiles_std"], False)[FROZEN_DESCRIPTORS].fillna(0).to_numpy()

    # ---------------------------------------------------------------- 0 cluster structure of K
    kc = pd.DataFrame({"cluster": clusters[K], "smiles": dev["smiles_std"][K]}).groupby("cluster").agg(n_K=("smiles", "size"), example=("smiles", "first"))
    kc["n_P_same_cluster"] = [int(((clusters == c) & P).sum()) for c in kc.index]
    kc = kc.sort_values("n_K", ascending=False)
    kc.to_csv(out / "second_class_K_clusters.csv")
    largest = kc.index[0]
    print(f"\n=== 0 CLUSTER STRUCTURE OF K: {int(K.sum())} compounds in {len(kc)} clusters; largest cluster holds {int(kc.n_K.iloc[0])} ({kc.n_K.iloc[0] / K.sum():.0%}) ===")
    print(kc.head(10).to_string())
    print(f"Clusters with both K and P members (analogs that differ in W236L response): {int((kc.n_P_same_cluster > 0).sum())} of {len(kc)}")
    try:
        picks = kc["example"].head(16).tolist()
        Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in picks], molsPerRow=4, subImgSize=(300, 240)).save(str(out / "example_second_class.png"))
    except Exception as error:  # noqa: BLE001
        print(f"(could not draw examples: {error})")

    # ---------------------------------------------------------------- R1-R3, twice
    results, desc_rows = [], []
    for tag, kmask in (("all K", K), (f"K without its largest cluster ({int(kc.n_K.iloc[0])} compounds)", K & (clusters != largest))):
        rows = np.where(kmask | P)[0]
        yk = kmask[rows].astype(int)
        if yk.sum() < 8:
            print(f"\n[{tag}] too few K compounds left; skipped.")
            continue
        r, d = analyse(tag, rows, yk, desc, d15, clusters, fps, args.n_boot, rng)
        results.append(r)
        desc_rows += d
        print(f"\n=== [{tag}] K n={r['n_K']} in {r['clusters_K']} clusters vs P n={r['n_P']} ===")
        print(pd.DataFrame(d).drop(columns="run").round(3).to_string(index=False))
        print(f"R1 descriptors: {r['R1_hits']} of {len(DECLARED)} exclude 0.5 -> {'PASS' if r['R1_pass'] else 'FAIL'} (needs >= 3)")
        print(f"R2 coherence: K->other-cluster K max similarity {r['coherence_K_to_K']:.3f} vs size-matched P subsets {r['coherence_K_to_P_subsets_mean']:.3f}, p = {r['R2_p']:.3f} -> {'PASS' if r['R2_pass'] else 'FAIL'}")
        print(f"R3 separability (217 descriptors, grouped CV): AUC {r['R3_auc']:.3f} [{r['R3_ci_low']:.3f}, {r['R3_ci_high']:.3f}] -> {'PASS' if r['R3_pass'] else 'FAIL'} (D15 for reference: {r['D15_auc_descriptive']:.3f})")
    pd.DataFrame(desc_rows).to_csv(out / "second_class_descriptors.csv", index=False)
    pd.DataFrame(results).to_csv(out / "second_class_rules.csv", index=False)

    # ---------------------------------------------------------------- full descriptor scan (descriptive)
    ydk = K[rows_all].astype(int)
    scan = []
    for j, name in enumerate(DESC_NAMES):
        x = desc[rows_all, j]
        if np.isfinite(x).sum() > 50 and np.nanstd(x) > 0:
            scan.append((name, roc_auc(ydk, np.nan_to_num(x, nan=np.nanmedian(x)))))
    scan = pd.DataFrame(scan, columns=["descriptor", "auc_K_vs_P"])
    scan["strength"] = (scan.auc_K_vs_P - 0.5).abs()
    scan = scan.sort_values("strength", ascending=False)
    scan.drop(columns="strength").to_csv(out / "second_class_descriptor_scan.csv", index=False)
    print(f"\n=== FULL DESCRIPTOR SCAN K vs P (descriptive; {len(scan)} descriptors tested, so some of the top AUCs are expected by chance) ===")
    print(scan.head(10).drop(columns="strength").round(3).to_string(index=False))

    # ---------------------------------------------------------------- SMARTS shares with cluster bootstrap
    pos_rows = rows_all
    codes, uniq = pd.factorize(clusters[pos_rows])
    nC = len(uniq)
    kk = K[pos_rows]
    kcount = np.bincount(codes, weights=kk.astype(float), minlength=nC)
    pcount = np.bincount(codes, weights=(~kk).astype(float), minlength=nC)
    draws = rng.multinomial(nC, np.full(nC, 1.0 / nC), size=2000).astype(np.float32)
    Kt, Pt = draws @ kcount, draws @ pcount
    ok = (Kt > 0) & (Pt > 0)
    mols = [Chem.MolFromSmiles(dev["smiles_std"][i]) for i in pos_rows]
    srows = []
    for name, (smarts, _) in PATTERNS.items():
        q = Chem.MolFromSmarts(smarts)
        has = np.array([m.HasSubstructMatch(q) for m in mols])
        kh = np.bincount(codes, weights=(has & kk).astype(float), minlength=nC)
        ph = np.bincount(codes, weights=(has & ~kk).astype(float), minlength=nC)
        diff = ((draws @ kh)[ok] / Kt[ok]) - ((draws @ ph)[ok] / Pt[ok])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        srows.append({"pattern": name, "K_with": int((has & kk).sum()), "K_share": float((has & kk).sum() / kk.sum()), "P_with": int((has & ~kk).sum()),
                      "P_share": float((has & ~kk).sum() / (~kk).sum()), "share_diff_K_minus_P": float((has & kk).sum() / kk.sum() - (has & ~kk).sum() / (~kk).sum()),
                      "ci_low": float(lo), "ci_high": float(hi), "K_clusters_with": int(len(set(clusters[pos_rows][has & kk]))), "ci_excludes_0": bool(lo > 0 or hi < 0)})
    sm = pd.DataFrame(srows)
    sm.to_csv(out / "second_class_smarts.csv", index=False)
    print("\n=== SMARTS shares, K vs P (difference of shares with cluster-bootstrap CI; 25 patterns, descriptive) ===")
    print(sm.sort_values("share_diff_K_minus_P", key=lambda s: s.abs(), ascending=False).head(10).round(3).to_string(index=False))

    # ---------------------------------------------------------------- AID 2603 and PAINS
    print("\n=== AID 2603 (56-compound mode-of-action set) and PAINS among positives ===")
    t = pd.crosstab(np.where(K, "K", np.where(P, "P", "other"))[y == 1], dev["conf_2603"].to_numpy()[y == 1])
    print(t.to_string())
    print(f"PAINS share: K {dev['pains'][K].mean():.1%}, P {dev['pains'][P].mean():.1%}")

    # ---------------------------------------------------------------- 9 reactive-group check
    oof_path = DIRS["reports"] / "hts_dev_oof_scores.csv"
    oof_scores = None
    if oof_path.exists():
        tmp = pd.read_csv(oof_path)
        if len(tmp) == len(dev) and (tmp["cid"].to_numpy() == dev["cid"].to_numpy()).all():
            oof_scores = tmp
    if not args.skip_reactive:
        reactive_check(dev, y, w, clusters, folds, K, P, largest, oof_scores, args.n_boot, rng, out)
    aid2603_test(dev, y, clusters, folds, oof_scores, largest, args.n_boot, rng)

    # ---------------------------------------------------------------- dedicated K model vs C2
    if not args.skip_model and oof_path.exists():
        oof = pd.read_csv(oof_path)
        if len(oof) == len(dev) and (oof["cid"].to_numpy() == dev["cid"].to_numpy()).all():
            keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
            models = Models(counts, desc, np.zeros((len(dev), 1)), keep)
            params = dict(DEFAULT_C2)
            cp = DIRS["reports"] / "hts_final_candidate.json"
            if cp.exists():
                cj = json.loads(cp.read_text())
                params = dict(cj.get("best_params", {}).get("C2") or DEFAULT_C2)
            if args.quick:
                params = {"lr": 0.1, "leaves": 15, "iters": 60}
            yK = K.astype(int)
            usable = K | (y == 0)
            sK = np.zeros(len(dev))
            for f in range(5):
                te, tr = np.where(folds == f)[0], np.where((folds != f) & usable)[0]
                sK[te] = models.predict("C2", params, tr, te, yK)
            m = usable
            rk_new, rk_c2 = fold_rank(sK, folds)[m], fold_rank(oof["score_C2"].to_numpy(), folds)[m]
            d, ci = paired_ci(yK[m], rk_new, rk_c2, clusters[m], args.n_boot, rng)
            print(f"\n=== DEDICATED K MODEL (trained on K positives vs negatives, {params}) vs C2, on negatives + K positives ===")
            print(f"  dedicated AUC {roc_auc(yK[m], rk_new):.3f}; C2 AUC {roc_auc(yK[m], rk_c2):.3f}; difference {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] "
                  f"-> {'dedicated model better' if ci[0] > 0 else 'no evidence a dedicated model helps'}")
        else:
            print("\nhts_dev_oof_scores.csv does not match the dev rows; dedicated-model comparison skipped.")

    # ---------------------------------------------------------------- verdict
    print("\n=== VERDICT BY THE PRE-DECLARED RULES (R1 AND R2 AND R3, in BOTH runs) ===")
    for r in results:
        print(f"  [{r['tag']}]: R1 {'PASS' if r['R1_pass'] else 'FAIL'}, R2 {'PASS' if r['R2_pass'] else 'FAIL'}, R3 {'PASS' if r['R3_pass'] else 'FAIL'}")
    full = len(results) == 2 and all(r["all_pass"] for r in results)
    print(f"  Second class supported on dev: {'YES (a hypothesis for one confirmation on the locked rows, E20)' if full else 'NO / INCONCLUSIVE'}")
    print("Reminder: n is small, the P group may contain assay artefacts, and a mechanism cannot be inferred from this. Log the outcome in docs/experiment_log.md (E20).")


if __name__ == "__main__":
    main()