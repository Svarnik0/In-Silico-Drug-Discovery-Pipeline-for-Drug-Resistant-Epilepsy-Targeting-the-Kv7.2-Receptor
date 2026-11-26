#!/usr/bin/env python
"""
Benchmark-bias and model-validity checks on the DEV folds (3 and 4). Read-only on your data; writes reports/bias_checks/.

Why: a jump from G (AUC 0.72) to G + simple descriptors (0.81) can be a real gain or a benchmark artifact (ChEMBL
openers vs ZINC decoys differ in "style", e.g. aromatic ring count, hydrophobic fraction, compactness, and the decoys
were NOT matched on those). This script runs the checks that tell the two apart.

Checks
  1 PROCESSING PARITY   do actives, decoys and real negatives look like they went through the same standardisation?
                        (re-standardise, stereo, charges, fragments/salts, isotopes, canonical stability, unusual elements)
  2 DISTRIBUTIONS       actives vs decoys vs real negatives for every style descriptor + single-descriptor AUCs
  3 LIGAND-ONLY CONTROL descriptors alone (no docking, no similarity); similarity + descriptors without docking
  4 REAL NEGATIVES      models trained on actives-vs-decoys, scored on actives vs your real ChEMBL negatives
  5 STRATIFIED / MATCHED AUC within strata (aromatic rings, compactness) and on decoy subsets matched on style descriptors
  6 FORK COUNT          cluster-bootstrap SEs, a fixed simplicity rule instead of picking the top AUC, an optimism allowance

All models use ONE fixed regularisation (C = 1, as for G) and are trained on one dev fold and tested on the other.
Pooled metrics use within-fold rank normalisation (pooling raw probabilities from separately trained models is unreliable).
Intervals are cluster bootstraps (the unit that defines your folds), never compound bootstraps.

Pre-declared reading of the results
  LIGAND-ONLY:   if the best descriptor-only model comes within 0.03 AUC of the best G+descriptor model -> descriptors explain the gain
  REAL NEGATIVES: AUC <= 0.55 -> not supported; CI includes 0.5 -> inconclusive; CI lower bound > 0.5 -> supported
  MATCHED:       a G+descriptor advantage over G of at least 0.02 that falls below 0.01 on the style-matched decoys -> style bias
                 (if there was no advantage to begin with, there is nothing to explain)
  PARITY:        any flag whose prevalence differs by >= 5 percentage points between actives and decoys (p < 0.01) -> investigate

Usage: python scripts/bias_checks.py            (add --with-3d for 3D compactness descriptors; --extra-features FILE for your own)
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdDistGeom, rdMolDescriptors
from scipy.stats import fisher_exact, mannwhitneyu, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_benchmark import standardize
from common import DIRS, ensure_directories
from metrics import enrichment_factor, roc_auc

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=FutureWarning)

REAL_NEG = ["opener_weak", "opener_inactive", "blocker"]
DEV_FOLDS = [3, 4]
G_FEATURES = ["similarity", "pore_favorable", "ser303_feature", "multipose_fraction", "vsd_favorable"]
MULTIPOSE_CANDIDATES = ["hbond_pose_fraction", "pose_hbond_fraction", "fraction_hbond_poses", "hbond_fraction",
                        "polar_contact_fraction", "pose_fraction"]
MATCHED6 = ["mol_weight", "logp", "tpsa", "hbd", "hba", "rot_bonds"]
STYLE_PLOT = ["aromatic_rings", "aromatic_atom_fraction", "hydrophobic_fraction", "hydrophobic_atoms", "fsp3", "ring_count",
              "kappa1", "kappa2", "kappa3", "flex_phi", "heteroatom_fraction", "n_heavy"]
SEED = 2026


# ----------------------------------------------------------------------------- descriptors
def describe(mol, with_3d):
    ha = max(mol.GetNumHeavyAtoms(), 1)
    atoms = list(mol.GetAtoms())
    hyd = sum(1 for a in atoms if a.GetAtomicNum() in (9, 17, 35, 53) or
              (a.GetAtomicNum() == 6 and all(n.GetAtomicNum() in (1, 6, 9, 17, 35, 53) for n in a.GetNeighbors())))
    kappa1, kappa2, kappa3 = (rdMolDescriptors.CalcKappa1(mol), rdMolDescriptors.CalcKappa2(mol), rdMolDescriptors.CalcKappa3(mol))
    row = {
        "n_heavy": ha, "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "aromatic_atom_fraction": sum(a.GetIsAromatic() for a in atoms) / ha,
        "ring_count": rdMolDescriptors.CalcNumRings(mol), "fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "hydrophobic_atoms": hyd, "hydrophobic_fraction": hyd / ha,
        "halogen_count": sum(a.GetAtomicNum() in (9, 17, 35, 53) for a in atoms),
        "heteroatom_fraction": sum(a.GetAtomicNum() in (7, 8, 15, 16) for a in atoms) / ha,
        "logp_per_heavy": Crippen.MolLogP(mol) / ha, "kappa1": kappa1, "kappa2": kappa2, "kappa3": kappa3,
        "flex_phi": kappa1 * kappa2 / ha, "balaban_j": Descriptors.BalabanJ(mol),
        "mol_weight": Descriptors.MolWt(mol), "logp": Crippen.MolLogP(mol), "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol), "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol)}
    if with_3d:
        row.update({"rgyr_norm": np.nan, "pbf": np.nan, "asphericity": np.nan})
        try:
            with_h = Chem.AddHs(mol)
            params = rdDistGeom.ETKDGv3()
            params.randomSeed = 7
            if rdDistGeom.EmbedMolecule(with_h, params) == 0:
                row["rgyr_norm"] = rdMolDescriptors.CalcRadiusOfGyration(with_h) / ha ** (1 / 3)
                row["pbf"] = rdMolDescriptors.CalcPBF(with_h)
                row["asphericity"] = rdMolDescriptors.CalcAsphericity(with_h)
        except Exception:  # noqa: BLE001
            pass
    return row


def descriptor_table(smiles, with_3d):
    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        rows.append(describe(mol, with_3d) if mol is not None else {})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- data assembly
def load_table(args):
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    decoys = pd.read_csv(DIRS["processed"] / f"kv7_decoys{args.decoys_tag}.csv")
    cluster_of = bench.set_index("inchikey")["cluster_id"] if "cluster_id" in bench else pd.Series(dtype=float)
    act, neg = bench[bench["class"] == "opener_potent"], bench[bench["class"].isin(REAL_NEG)]
    frames = [
        pd.DataFrame({"compound_id": act["inchikey"], "kind": "active", "group": "active", "fold": act["fold"], "smiles": act["smiles"],
                      "cluster": act["cluster_id"] if "cluster_id" in act else act["inchikey"]}),
        pd.DataFrame({"compound_id": decoys["decoy_id"], "kind": "decoy", "group": "decoy", "fold": decoys["fold"], "smiles": decoys["smiles"],
                      "cluster": decoys["decoy_for"].map(cluster_of).fillna(decoys["decoy_for"]) if len(cluster_of) else decoys["decoy_for"]}),
        pd.DataFrame({"compound_id": neg["inchikey"], "kind": "real_negative:" + neg["class"], "group": "real_negative", "fold": neg["fold"],
                      "smiles": neg["smiles"], "cluster": neg["cluster_id"] if "cluster_id" in neg else neg["inchikey"]})]
    df = pd.concat(frames, ignore_index=True)
    df["fold"] = df["fold"].astype(int)
    df = df[df["fold"].isin(args.folds)].reset_index(drop=True)
    df["label"] = (df["group"] == "active").astype(int)
    df["cluster"] = df["cluster"].astype(str)
    return df


def read_docking(path):
    table = pd.read_csv(path)
    table = table[table["status"].astype(str).str.lower().eq("ok")].drop_duplicates("compound_id", keep="last")
    return dict(zip(table["compound_id"], -pd.to_numeric(table["vina_score"], errors="coerce")))


def add_features(df, args):
    reports = DIRS["reports"]
    results = DIRS["docking_results"]
    base = pd.read_csv(Path(args.baseline) if args.baseline else reports / f"baseline_scores{args.decoys_tag}.csv")
    df = df.merge(base[["compound_id", "kind", "score"]].rename(columns={"score": "similarity"}), on=["compound_id", "kind"], how="left")
    pore_path = Path(args.pore_scores) if args.pore_scores else next(
        p for p in (results / "pore_7CR2_scores_backup.csv", results / "pore_7CR2_scores.csv") if p.exists())
    df["pore_favorable"] = df["compound_id"].map(read_docking(pore_path))
    vsd_path = Path(args.vsd_scores) if args.vsd_scores else results / "vsd_7CR1_scores.csv"
    df["vsd_favorable"] = df["compound_id"].map(read_docking(vsd_path)) if vsd_path.exists() else np.nan
    pose_path = Path(args.pose_file) if args.pose_file else reports / "pose_analysis_pore_7CR2_compounds.csv"
    pose = pd.read_csv(pose_path)
    df["ser303_feature"] = df["compound_id"].map(dict(zip(pose["compound_id"], pd.to_numeric(pose[args.ser303_col], errors="coerce"))))
    multi_path = Path(args.multipose_file) if args.multipose_file else reports / "pore_7CR2_hbond_compounds_all.csv"
    multi = pd.read_csv(multi_path)
    col = next((c for c in MULTIPOSE_CANDIDATES if c in multi.columns), None)
    if col is None:
        raise SystemExit(f"No multi-pose column found in {multi_path}. Columns: {list(multi.columns)}")
    df["multipose_fraction"] = df["compound_id"].map(dict(zip(multi["compound_id"], pd.to_numeric(multi[col], errors="coerce"))))

    desc = descriptor_table(df["smiles"], args.with_3d)
    df = pd.concat([df, desc], axis=1)
    if args.extra_features:
        extra = pd.read_csv(args.extra_features)
        df = df.merge(extra, on="compound_id", how="left")
    return df


# ----------------------------------------------------------------------------- 1. processing parity
def parity_audit(df):
    rows = []
    for _, r in df.iterrows():
        s = r["smiles"]
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            rows.append({"compound_id": r["compound_id"], "parse_fail": 1})
            continue
        std = standardize(s)
        centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
        rows.append({
            "compound_id": r["compound_id"], "parse_fail": 0,
            "changes_on_restandardisation": int(std is None or Chem.MolToSmiles(std) != s),
            "not_canonical_stable": int(Chem.MolToSmiles(mol) != s),
            "has_stereo_in_smiles": int(any(c in s for c in "@/\\")),
            "unassigned_stereocentres": int(sum(1 for _, t in centers if t == "?") > 0),
            "has_charged_atom": int(any(a.GetFormalCharge() != 0 for a in mol.GetAtoms())),
            "net_charge_nonzero": int(Chem.GetFormalCharge(mol) != 0),
            "multi_fragment": int(len(Chem.GetMolFrags(mol)) > 1),
            "has_isotope": int(any(a.GetIsotope() != 0 for a in mol.GetAtoms())),
            "explicit_H_in_smiles": int("[H]" in s or "[2H]" in s),
            "unusual_element": int(any(a.GetSymbol() not in ("C", "N", "O", "F", "S", "Cl", "Br", "I", "P", "H") for a in mol.GetAtoms())),
            "smiles_length": len(s)})
    flags = pd.DataFrame(rows)
    merged = df[["compound_id", "group"]].merge(flags, on="compound_id", how="left")
    out, flagged = [], []
    binary = [c for c in flags.columns if c not in ("compound_id", "smiles_length")]
    for col in binary:
        a, d = merged.loc[merged.group == "active", col].dropna(), merged.loc[merged.group == "decoy", col].dropna()
        if len(a) < 10 or len(d) < 10:
            continue
        table = [[int(a.sum()), int(len(a) - a.sum())], [int(d.sum()), int(len(d) - d.sum())]]
        p = fisher_exact(table)[1]
        diff = a.mean() - d.mean()
        n = merged.loc[merged.group == "real_negative", col].dropna()
        out.append({"flag": col, "actives": round(a.mean(), 3), "decoys": round(d.mean(), 3),
                    "real_negatives": round(n.mean(), 3) if len(n) else np.nan, "diff_pp": round(100 * diff, 1), "fisher_p": p})
        if abs(diff) >= 0.05 and p < 0.01:
            flagged.append(col)
    a, d = merged.loc[merged.group == "active", "smiles_length"], merged.loc[merged.group == "decoy", "smiles_length"]
    out.append({"flag": "smiles_length (mean)", "actives": round(a.mean(), 1), "decoys": round(d.mean(), 1), "real_negatives": np.nan,
                "diff_pp": np.nan, "fisher_p": mannwhitneyu(a.dropna(), d.dropna()).pvalue})
    table = pd.DataFrame(out)
    return table, flagged, int(flags["parse_fail"].sum())


# ----------------------------------------------------------------------------- 2. distributions
def distribution_report(df, out_dir, columns):
    rows = []
    for col in columns:
        part = df[df.group.isin(["active", "decoy"]) & df[col].notna()]
        y = (part.group == "active").to_numpy()
        auc = roc_auc(y, part[col].to_numpy())
        sd = part[col].std() or 1.0
        rows.append({"descriptor": col, "auc_active_vs_decoy": auc, "abs_auc_minus_half": abs(auc - 0.5),
                     "smd_active_minus_decoy": (part.loc[part.group == "active", col].mean() - part.loc[part.group == "decoy", col].mean()) / sd,
                     "active_mean": part.loc[part.group == "active", col].mean(), "decoy_mean": part.loc[part.group == "decoy", col].mean(),
                     "realneg_mean": df.loc[(df.group == "real_negative") & df[col].notna(), col].mean()})
    table = pd.DataFrame(rows).sort_values("abs_auc_minus_half", ascending=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = [c for c in columns if c in df]
        n = len(cols)
        ncol = 4
        fig, axes = plt.subplots(math.ceil(n / ncol), ncol, figsize=(4 * ncol, 2.8 * math.ceil(n / ncol)))
        for ax, col in zip(np.atleast_1d(axes).ravel(), cols):
            values = df[col].dropna()
            bins = np.histogram_bin_edges(values, bins=20)
            for g, color in (("decoy", "#888888"), ("active", "#d62728"), ("real_negative", "#1f77b4")):
                v = df.loc[(df.group == g) & df[col].notna(), col]
                if len(v):
                    ax.hist(v, bins=bins, density=True, alpha=0.45, color=color, label=f"{g} (n={len(v)})")
            auc = table.loc[table.descriptor == col, "auc_active_vs_decoy"].iloc[0]
            ax.set_title(f"{col}  (AUC {auc:.2f})", fontsize=9)
            ax.tick_params(labelsize=7)
        for ax in np.atleast_1d(axes).ravel()[n:]:
            ax.axis("off")
        np.atleast_1d(axes).ravel()[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "distributions.png", dpi=130)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print("  (plot skipped:", exc, ")")
    return table


# ----------------------------------------------------------------------------- models
def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="liblinear", max_iter=5000, random_state=SEED))


def define_models(df, args):
    sets = {"HYD_AROM": ["hydrophobic_fraction", "aromatic_rings", "aromatic_atom_fraction"],
            "COMPACT": ["kappa1", "kappa2", "kappa3", "flex_phi"] + (["rgyr_norm", "pbf", "asphericity"] if args.with_3d else []),
            "HYD_AROM_COUNT": ["hydrophobic_atoms", "aromatic_rings"], "MATCHED6": MATCHED6,
            "ALL_DESC": ["n_heavy", "aromatic_rings", "aromatic_atom_fraction", "ring_count", "fsp3", "hydrophobic_atoms", "hydrophobic_fraction",
                         "halogen_count", "heteroatom_fraction", "logp_per_heavy", "kappa1", "kappa2", "kappa3", "flex_phi", "balaban_j"]}
    for spec in args.extra_set or []:
        name, cols = spec.split("=")
        sets[name] = cols.split(",")
    models = {"A_similarity_only": (["similarity"], "raw"), "G": (G_FEATURES, "lr")}
    for name in ("MATCHED6", "HYD_AROM", "COMPACT", "HYD_AROM_COUNT", "ALL_DESC"):
        models[f"L_{name}"] = (sets[name], "lr")           # ligand-only control
    models["S_HYD_AROM"] = (["similarity"] + sets["HYD_AROM"], "lr")  # similarity + descriptors, NO docking
    for name in ["HYD_AROM", "COMPACT", "HYD_AROM_COUNT", "ALL_DESC"] + [k for k in sets if k not in ("HYD_AROM", "COMPACT", "HYD_AROM_COUNT", "ALL_DESC", "MATCHED6")]:
        models[f"G+{name}"] = (G_FEATURES + sets[name], "lr")
    for name, (features, _) in models.items():
        missing = [f for f in features if f not in df.columns]
        if missing:
            raise SystemExit(f"Model {name}: missing feature columns {missing}")
    return models, sets


def oof_predictions(df, models, folds):
    needed_all = sorted({f for feats, _ in models.values() for f in feats})
    pool = df[df.group.isin(["active", "decoy"]) & df[needed_all].notna().all(axis=1)]
    preds = {}
    for name, (features, mode) in models.items():
        s = pd.Series(np.nan, index=df.index)
        for test_fold in folds:
            test = df[(df.fold == test_fold) & df[features].notna().all(axis=1)]
            if mode == "raw":
                s.loc[test.index] = test[features[0]]
            else:
                train = pool[pool.fold != test_fold]
                fitted = make_model().fit(train[features], train["label"])
                s.loc[test.index] = fitted.predict_proba(test[features])[:, 1]
        preds[name] = s
    return preds, pool.index


def fold_ranks(df, scores, groups, restrict_index=None):
    """Within-fold percentile ranks among compounds of the given groups (for pooling across separately trained models)."""
    sel = df[df.group.isin(groups) & scores.notna()]
    if restrict_index is not None:
        sel = sel.loc[sel.index.intersection(restrict_index)]
    parts = [pd.Series(rankdata(scores.loc[p.index]) / len(p), index=p.index) for _, p in sel.groupby("fold")]
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def cluster_bootstrap(y, clusters, stat_fn, n_boot, rng):
    codes, _ = pd.factorize(clusters)
    rows = [np.where(codes == k)[0] for k in range(codes.max() + 1)]
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        if y[idx].sum() < 2 or (1 - y[idx]).sum() < 2:
            continue
        values.append(stat_fn(idx))
    return np.array(values)


def auc_ci(y, s, clusters, n_boot, rng):
    values = cluster_bootstrap(y, clusters, lambda i: roc_auc(y[i], s[i]), n_boot, rng)
    if len(values) < 50:
        return roc_auc(y, s), (np.nan, np.nan), np.nan
    return roc_auc(y, s), (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))), float(values.std())


def paired_ci(y, s1, s2, clusters, n_boot, rng):
    values = cluster_bootstrap(y, clusters, lambda i: roc_auc(y[i], s1[i]) - roc_auc(y[i], s2[i]), n_boot, rng)
    obs = roc_auc(y, s1) - roc_auc(y, s2)
    if len(values) < 50:
        return obs, (np.nan, np.nan)
    return float(obs), (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))


def stratified_auc(df, ranks, strata, min_each=5):
    part = df.loc[ranks.index]
    total, weight, covered = 0.0, 0.0, 0
    for _, g in part.groupby(strata):
        a, d = g[g.label == 1], g[g.label == 0]
        if len(a) >= min_each and len(d) >= min_each:
            w = len(a) * len(d)
            total += w * roc_auc(g.label.to_numpy(), ranks.loc[g.index].to_numpy())
            weight += w
            covered += len(a)
    n_act = int((part.label == 1).sum())
    return (total / weight if weight else np.nan), (covered / n_act if n_act else 0.0)


def matched_evaluation(df, rank_ad, reps, k, rng):
    dev = df[df.group.isin(["active", "decoy"]) & df.index.isin(rank_ad[next(iter(rank_ad))].index)].copy()
    cols = ["hydrophobic_fraction", "flex_phi", "aromatic_atom_fraction"]
    z = ((dev[cols] - dev[cols].mean()) / dev[cols].std()).to_numpy()
    pos = {idx: i for i, idx in enumerate(dev.index)}
    fold, abin, grp = dev["fold"].to_numpy(), dev["aromatic_bin"].to_numpy(), dev["group"].to_numpy()
    act_idx = np.where(grp == "active")[0]
    dec_idx = np.where(grp == "decoy")[0]
    auc = {name: [] for name in rank_ad}
    smd = []
    kept = []
    style = ["aromatic_rings", "aromatic_atom_fraction", "hydrophobic_fraction", "hydrophobic_atoms", "flex_phi", "kappa2"]
    sd = dev[style].std().to_numpy()
    values = dev[style].to_numpy()
    for _ in range(reps):
        used = np.zeros(len(dev), dtype=bool)
        sel_a, sel_d = [], []
        for i in rng.permutation(act_idx):
            cand = dec_idx[(fold[dec_idx] == fold[i]) & (abin[dec_idx] == abin[i]) & ~used[dec_idx]]
            if len(cand) == 0:
                continue
            take = cand[np.argsort(((z[cand] - z[i]) ** 2).sum(axis=1))[:k]]
            used[take] = True
            sel_a.append(i)
            sel_d.extend(take)
        if len(sel_a) < 20:
            continue
        kept.append(len(sel_a))
        idx = np.array(sel_a + sel_d)
        y = np.r_[np.ones(len(sel_a)), np.zeros(len(sel_d))]
        names = dev.index[idx]
        for name, r in rank_ad.items():
            auc[name].append(roc_auc(y, r.loc[names].to_numpy()))
        smd.append((values[sel_a].mean(axis=0) - values[sel_d].mean(axis=0)) / sd)
    return ({n: (float(np.mean(v)), float(np.std(v))) for n, v in auc.items() if v},
            dict(zip(style, np.mean(smd, axis=0))) if smd else {}, float(np.mean(kept)) if kept else 0.0)


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", nargs="+", type=int, default=DEV_FOLDS)
    parser.add_argument("--decoys-tag", default="_uncapped")
    parser.add_argument("--baseline"), parser.add_argument("--pore-scores"), parser.add_argument("--vsd-scores")
    parser.add_argument("--pose-file"), parser.add_argument("--multipose-file")
    parser.add_argument("--ser303-col", default="hit_S303")
    parser.add_argument("--extra-features", help="CSV with compound_id plus your own feature columns")
    parser.add_argument("--extra-set", action="append", help="NAME=col1,col2 (a descriptor set built from --extra-features columns)")
    parser.add_argument("--with-3d", action="store_true")
    parser.add_argument("--drop-g-feature", action="append", default=[], help="remove a feature from G (e.g. vsd_favorable) so models can be scored on compounds that lack it")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--match-reps", type=int, default=100)
    parser.add_argument("--match-k", type=int, default=3)
    parser.add_argument("--forks-tried", type=int, default=0, help="how many model variants you tried in total (for the optimism allowance)")
    args = parser.parse_args()
    if set(args.folds) - set(DEV_FOLDS):
        raise SystemExit("Only the DEV folds (3, 4) may be analysed here; folds 0-2 are the locked test set.")

    ensure_directories()
    out_dir = DIRS["reports"] / "bias_checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    global G_FEATURES
    G_FEATURES = [f for f in G_FEATURES if f not in args.drop_g_feature]
    df = add_features(load_table(args), args)
    df["aromatic_bin"] = df["aromatic_rings"].clip(upper=4).clip(lower=1)
    models, sets = define_models(df, args)
    print(f"Dev folds {args.folds}: " + ", ".join(f"{g} {int((df.group == g).sum())}" for g in ("active", "decoy", "real_negative")))
    coverage = pd.DataFrame({f: df.groupby("group")[f].apply(lambda s: s.notna().mean()) for f in G_FEATURES}).round(3)
    print("\nFeature coverage per group (share non-missing):\n" + coverage.to_string())

    summary = {"folds": args.folds, "coverage": coverage.to_dict()}

    # ---- 1 parity
    print("\n=== 1. PROCESSING PARITY ===")
    parity, flagged, n_fail = parity_audit(df)
    parity.to_csv(out_dir / "parity_audit.csv", index=False)
    print(parity.round(3).to_string(index=False))
    print(f"SMILES that failed to parse: {n_fail}")
    parity_verdict = "PASS" if not flagged and n_fail == 0 else f"INVESTIGATE: {flagged}"
    print("Parity verdict:", parity_verdict)
    summary["parity"] = {"verdict": parity_verdict, "flagged": flagged, "parse_failures": n_fail}

    # ---- 2 distributions
    print("\n=== 2. DISTRIBUTIONS (actives vs decoys), sorted by single-descriptor AUC ===")
    dist_cols = [c for c in STYLE_PLOT + (["rgyr_norm", "pbf", "asphericity"] if args.with_3d else []) if c in df]
    dist = distribution_report(df, out_dir, dist_cols)
    dist.to_csv(out_dir / "descriptor_distributions.csv", index=False)
    print(dist.round(3).to_string(index=False))
    print("Plot:", out_dir / "distributions.png")
    summary["top_single_descriptors"] = dist.head(5).to_dict("records")

    # ---- models
    preds, pool_index = oof_predictions(df, models, args.folds)
    ranks_ad = {n: fold_ranks(df, s, ("active", "decoy"), pool_index) for n, s in preds.items()}
    ranks_ar = {n: fold_ranks(df, s, ("active", "real_negative")) for n, s in preds.items()}
    common = ranks_ad["G"].index
    for name in ranks_ad:
        ranks_ad[name] = ranks_ad[name].loc[ranks_ad[name].index.intersection(common)]
    y_ad = df.loc[common, "label"].to_numpy()
    clusters_ad = df.loc[common, "cluster"].to_numpy()

    rows = []
    for name, (features, _) in models.items():
        r = ranks_ad[name].loc[common].to_numpy()
        auc, ci, se = auc_ci(y_ad, r, clusters_ad, args.n_boot, rng)
        per_fold = {f: roc_auc(df.loc[common[df.loc[common, "fold"] == f], "label"].to_numpy(), ranks_ad[name].loc[common[df.loc[common, "fold"] == f]].to_numpy()) for f in args.folds}
        rows.append({"model": name, "n_features": len(features), "pooled_auc": auc, "ci_low": ci[0], "ci_high": ci[1], "se": se,
                     **{f"auc_fold{f}": v for f, v in per_fold.items()},
                     "ef1": enrichment_factor(y_ad, r, 0.01), "ef5": enrichment_factor(y_ad, r, 0.05)})
    table = pd.DataFrame(rows)

    # ---- 3 ligand-only control
    print("\n=== 3. LIGAND-ONLY CONTROL (actives vs decoys, trained on one dev fold, tested on the other, rank-normalised) ===")
    print(table.round(3).to_string(index=False))
    gd = table[table.model.str.startswith("G+")]
    ld = table[table.model.str.startswith("L_")]
    best_g, best_l = gd.sort_values("pooled_auc").iloc[-1], ld.sort_values("pooled_auc").iloc[-1]
    gdiff, gci = paired_ci(y_ad, ranks_ad[best_g.model].loc[common].to_numpy(), ranks_ad["G"].loc[common].to_numpy(), clusters_ad, args.n_boot, rng)
    ligand_explains = best_l.pooled_auc >= best_g.pooled_auc - 0.03
    print(f"\nBest G+descriptor model: {best_g.model} ({best_g.pooled_auc:.3f});  G alone: {table.set_index('model').loc['G', 'pooled_auc']:.3f};  "
          f"gain over G {gdiff:+.3f} [{gci[0]:+.3f}, {gci[1]:+.3f}]")
    print(f"Best ligand-only model:  {best_l.model} ({best_l.pooled_auc:.3f}) -> "
          + ("DESCRIPTORS ALONE REPRODUCE THE GAIN (within 0.03)" if ligand_explains else "descriptors alone do not reach the G+descriptor level"))
    print("\nPaired differences (cluster bootstrap; a CI that includes 0 means the difference is NOT statistically resolved):")
    for a_name, b_name in [("L_ALL_DESC", "G"), ("L_COMPACT", "G"), ("G+ALL_DESC", "L_ALL_DESC"), ("G+COMPACT", "L_COMPACT"), ("G+ALL_DESC", "G")]:
        if a_name in ranks_ad and b_name in ranks_ad:
            d_, ci_ = paired_ci(y_ad, ranks_ad[a_name].loc[common].to_numpy(), ranks_ad[b_name].loc[common].to_numpy(), clusters_ad, args.n_boot, rng)
            print(f"  {a_name} minus {b_name}: {d_:+.3f} [{ci_[0]:+.3f}, {ci_[1]:+.3f}]")
    ligand_beats_g = [n for n in ld.model if table.set_index("model").loc[n, "pooled_auc"] >= table.set_index("model").loc["G", "pooled_auc"] - 0.03]
    if ligand_beats_g:
        print(f"LIGAND-ONLY MODELS THAT MATCH OR BEAT G (within 0.03): {ligand_beats_g} -> docking and similarity are not what drives performance")
    sim_desc = table.set_index("model").loc["S_HYD_AROM", "pooled_auc"]
    print(f"Similarity + descriptors without docking (S_HYD_AROM): {sim_desc:.3f} vs G+HYD_AROM "
          f"{table.set_index('model').loc['G+HYD_AROM', 'pooled_auc']:.3f} -> docking adds "
          f"{table.set_index('model').loc['G+HYD_AROM', 'pooled_auc'] - sim_desc:+.3f} on top of similarity + descriptors")
    summary["ligand_only"] = {"best_G_plus_desc": best_g.model, "best_G_plus_desc_auc": best_g.pooled_auc, "G_auc": float(table.set_index("model").loc["G", "pooled_auc"]),
                              "gain_over_G": gdiff, "gain_ci": gci, "best_ligand_only": best_l.model, "best_ligand_only_auc": best_l.pooled_auc,
                              "descriptors_explain_gain": bool(ligand_explains), "S_HYD_AROM_auc": sim_desc}

    # ---- 4 real negatives
    print("\n=== 4. REAL NEGATIVES (actives vs your real ChEMBL negatives: weak / inactive / blocker) ===")
    rn_rows = []
    for name in models:
        r = ranks_ar[name]
        idx = r.index
        if (df.loc[idx, "group"] == "real_negative").sum() < 5:
            rn_rows.append({"model": name, "n_real_neg": int((df.loc[idx, "group"] == "real_negative").sum()), "auc": np.nan, "ci_low": np.nan, "ci_high": np.nan})
            continue
        yv = df.loc[idx, "label"].to_numpy()
        auc, ci, _ = auc_ci(yv, r.to_numpy(), df.loc[idx, "cluster"].to_numpy(), args.n_boot, rng)
        verdict = "SUPPORTED" if ci[0] > 0.5 else ("NOT SUPPORTED" if auc <= 0.55 else "INCONCLUSIVE")
        rn_rows.append({"model": name, "n_real_neg": int((yv == 0).sum()), "auc": auc, "ci_low": ci[0], "ci_high": ci[1], "reading": verdict})
    realneg = pd.DataFrame(rn_rows)
    print(realneg.round(3).to_string(index=False))
    print("(n is small: expect wide intervals. Models needing docking features are scored only on real negatives that have them.)")
    if realneg["auc"].isna().any():
        missing_models = list(realneg.loc[realneg["auc"].isna(), "model"])
        print(f"NOTE: no real negatives could be scored for {missing_models}: they lack docking features (check the coverage table). "
              "Dock them, or rerun with --drop-g-feature vsd_favorable.")
    class_rows = []
    for name in models:
        r = ranks_ar[name]
        if r.empty:
            continue
        kinds = df.loc[r.index, "kind"]
        for cls in REAL_NEG:
            idx = r.index[(kinds == f"real_negative:{cls}") | (kinds == "active")]
            yv = df.loc[idx, "label"].to_numpy()
            if (yv == 0).sum() >= 3:
                class_rows.append({"model": name, "negative_class": cls, "n_neg": int((yv == 0).sum()), "auc": roc_auc(yv, r.loc[idx].to_numpy())})
    if class_rows:
        by_class = pd.DataFrame(class_rows).pivot(index="model", columns="negative_class", values="auc").round(3)
        counts = pd.DataFrame(class_rows).drop_duplicates("negative_class").set_index("negative_class")["n_neg"].to_dict()
        print(f"AUC against each real-negative class separately (n per class: {counts}); weak/inactive analogs are the informative ones, blockers are a different chemotype:")
        print(by_class.to_string())
        summary["real_negatives_by_class"] = by_class.to_dict()
    summary["real_negatives"] = realneg.to_dict("records")

    # ---- 5 stratified / matched
    print("\n=== 5. STRATIFIED AND MATCHED COMPARISONS ===")
    df["compact_tertile"] = pd.qcut(df["flex_phi"], 3, labels=False, duplicates="drop")
    strat_rows = []
    for name in models:
        r = ranks_ad[name].loc[common]
        a1, c1 = stratified_auc(df, r, "aromatic_bin")
        a2, c2 = stratified_auc(df, r, "compact_tertile")
        a3, c3 = stratified_auc(df, r, ["aromatic_bin", "compact_tertile"])
        strat_rows.append({"model": name, "overall": table.set_index("model").loc[name, "pooled_auc"], "within_aromatic_bins": a1,
                           "within_compactness_tertiles": a2, "within_both": a3, "share_actives_covered_both": c3})
    strat = pd.DataFrame(strat_rows)
    print("Within-stratum AUC (weighted over strata with >= 5 actives and >= 5 decoys):")
    print(strat.round(3).to_string(index=False))
    matched, smd, mean_kept = matched_evaluation(df, {n: ranks_ad[n].loc[common] for n in models}, args.match_reps, args.match_k, rng)
    print(f"\nDecoy subsets matched on aromatic bin (exact), hydrophobic fraction, compactness and aromatic fraction "
          f"({args.match_k} decoys per active, {mean_kept:.0f} actives matched per repeat, {args.match_reps} repeats):")
    match_table = pd.DataFrame([{"model": n, "matched_auc_mean": m, "matched_auc_sd": s,
                                 "unmatched_auc": table.set_index("model").loc[n, "pooled_auc"], "change": m - table.set_index("model").loc[n, "pooled_auc"]}
                                for n, (m, s) in matched.items()])
    print(match_table.round(3).to_string(index=False))
    print("Balance after matching (standardised mean difference, actives - decoys):", {k: round(v, 2) for k, v in smd.items()})
    sanity = match_table.set_index("model").loc["L_ALL_DESC", "matched_auc_mean"] if "L_ALL_DESC" in match_table.model.values else np.nan
    print(f"Sanity check: the ligand-only descriptor model should fall to about 0.5 after matching; it is {sanity:.3f}")
    if best_g.model in matched and "G" in matched:
        adv_unmatched = table.set_index("model").loc[best_g.model, "pooled_auc"] - table.set_index("model").loc["G", "pooled_auc"]
        adv_matched = matched[best_g.model][0] - matched["G"][0]
        print(f"Advantage of {best_g.model} over G: unmatched {adv_unmatched:+.3f} -> matched {adv_matched:+.3f}")
    else:
        adv_unmatched = adv_matched = np.nan
    had_gain = bool(adv_unmatched >= 0.02)
    matching_ok = bool(sanity <= 0.60)
    matched_bias = bool(matching_ok and had_gain and adv_matched < 0.01)
    if not matching_ok:
        matched_text = (f"MATCHING INSUFFICIENT: the ligand-only model still reaches {sanity:.2f} on the matched decoys, so the "
                        "actives differ from decoys in descriptors that were not matched; this check cannot clear or convict")
    elif matched_bias:
        matched_text = "STYLE BIAS LIKELY (the gain collapses on matched decoys)"
    else:
        matched_text = "gain survives matching" if had_gain else "no G+descriptor gain over G to explain"
    print("Matched/stratified verdict:", matched_text)
    summary["matched"] = {"table": match_table.to_dict("records"), "balance_smd": smd, "descriptor_only_sanity_auc": sanity,
                          "adv_unmatched": adv_unmatched, "adv_matched": adv_matched, "style_bias_likely": matched_bias}
    summary["stratified"] = strat.to_dict("records")

    # ---- 6 fork count
    print("\n=== 6. FORK COUNT AND SELECTION RULE ===")
    n_models = len(models)
    n_forks = max(args.forks_tried, n_models)
    cand = table[table.model.str.startswith("G+")].copy()
    best = cand.sort_values("pooled_auc").iloc[-1]
    eligible = cand[cand.pooled_auc >= best.pooled_auc - best.se].sort_values(["n_features", "model"])
    chosen = eligible.iloc[0]
    allowance = float(table.se.mean() * math.sqrt(2 * math.log(max(n_forks, 2))))
    print(f"Models evaluated in this run: {n_models}; total variants tried (you said): {n_forks}.")
    print(f"Rule: among G+descriptor models within one bootstrap SE ({best.se:.3f}) of the best ({best.model}, {best.pooled_auc:.3f}), take the one with the fewest features.")
    print(f"Eligible: {list(eligible.model)}  ->  chosen by rule: {chosen.model} (AUC {chosen.pooled_auc:.3f}, {int(chosen.n_features)} features)")
    print(f"Rough optimism allowance for picking the best of {n_forks} noisy variants: about {allowance:.3f} AUC "
          f"(heuristic: SE x sqrt(2 ln N)), so treat {chosen.pooled_auc:.3f} as roughly {chosen.pooled_auc - allowance:.3f}.")
    pair = [(a, b) for a in eligible.model for b in eligible.model if a < b]
    for a, b in pair[:6]:
        d, ci = paired_ci(y_ad, ranks_ad[a].loc[common].to_numpy(), ranks_ad[b].loc[common].to_numpy(), clusters_ad, args.n_boot, rng)
        print(f"  {a} minus {b}: {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    summary["selection"] = {"chosen_by_rule": chosen.model, "chosen_auc": float(chosen.pooled_auc), "eligible": list(eligible.model),
                            "n_forks": n_forks, "optimism_allowance": allowance}

    # ---- chosen model vs similarity baseline (gate-2.3-style, dev folds)
    ch = chosen.model
    d_dec, ci_dec = paired_ci(y_ad, ranks_ad[ch].loc[common].to_numpy(), ranks_ad["A_similarity_only"].loc[common].to_numpy(), clusters_ad, args.n_boot, rng)
    idx_r = ranks_ar[ch].index.intersection(ranks_ar["A_similarity_only"].index)
    if (df.loc[idx_r, "group"] == "real_negative").sum() >= 5:
        yr = df.loc[idx_r, "label"].to_numpy()
        d_rn, ci_rn = paired_ci(yr, ranks_ar[ch].loc[idx_r].to_numpy(), ranks_ar["A_similarity_only"].loc[idx_r].to_numpy(), df.loc[idx_r, "cluster"].to_numpy(), args.n_boot, rng)
    else:
        d_rn, ci_rn = np.nan, (np.nan, np.nan)
    print(f"\nChosen model minus similarity baseline: decoys {d_dec:+.3f} [{ci_dec[0]:+.3f}, {ci_dec[1]:+.3f}]; "
          f"real negatives {d_rn:+.3f} [{ci_rn[0]:+.3f}, {ci_rn[1]:+.3f}]")
    summary["chosen_vs_baseline"] = {"decoys": [d_dec, *ci_dec], "real_negatives": [d_rn, *ci_rn]}
    summary["chosen_metrics"] = table[table.model == ch].to_dict("records")[0]

    # ---- verdict
    rn_best = realneg[realneg.model == ch]
    rn_reading = rn_best["reading"].iloc[0] if len(rn_best) and "reading" in rn_best and isinstance(rn_best["reading"].iloc[0], str) else "NO DATA"
    print("\n=== VERDICT (pre-declared rules) ===")
    verdicts = {"processing_parity": parity_verdict,
                "ligand_only_control": "DESCRIPTORS EXPLAIN THE GAIN" if ligand_explains else "gain not explained by descriptors alone",
                "real_negatives_for_chosen_model": rn_reading,
                "matched_stratified": matched_text,
                "ligand_only_vs_G": (f"ligand-only models match or beat G: {ligand_beats_g}" if ligand_beats_g else "G beats every ligand-only model by more than 0.03"),
                "fork_adjusted_auc": f"{chosen.pooled_auc:.3f} reported, about {chosen.pooled_auc - allowance:.3f} after a rough selection allowance"}
    for k, v in verdicts.items():
        print(f"  {k}: {v}")
    has_gain = bool(gdiff >= 0.02)
    resolved = bool(gci[0] > 0)
    suspect = has_gain and (ligand_explains or matched_bias or rn_reading == "NOT SUPPORTED" or bool(ligand_beats_g) or not matching_ok)
    if ligand_beats_g:
        overall = (f"{ligand_beats_g} (no docking, no similarity) match or beat G, so the structure-based features are not what drives performance. "
                   "Whether the descriptor signal is real SAR or library style is decided by the real-negative and HTS checks, not by decoy-based AUC."
                   + ("" if resolved else " The G+descriptor gain is not statistically resolved with cluster-level intervals."))
    elif not has_gain:
        overall = "G + descriptors does not improve on G here (gain over G is within noise), so there is no improvement to explain."
    elif suspect:
        overall = ("the improvement is NOT trustworthy as evidence of binding-related signal; fix the benchmark (rebuild decoys matched on these "
                   "descriptors, or use real HTS negatives) before improving the model.")
    else:
        overall = "no check flags the improvement as an artifact so far; it still needs the locked-fold test."
    print("\nOverall:", overall)
    summary["verdicts"], summary["overall_suspect"] = verdicts, bool(suspect)
    summary["gain_statistically_resolved"] = resolved

    table.to_csv(out_dir / "model_table.csv", index=False)
    realneg.to_csv(out_dir / "real_negative_table.csv", index=False)
    strat.to_csv(out_dir / "stratified_table.csv", index=False)
    match_table.to_csv(out_dir / "matched_table.csv", index=False)
    (out_dir / "bias_summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("\nSaved to", out_dir)


if __name__ == "__main__":
    main()