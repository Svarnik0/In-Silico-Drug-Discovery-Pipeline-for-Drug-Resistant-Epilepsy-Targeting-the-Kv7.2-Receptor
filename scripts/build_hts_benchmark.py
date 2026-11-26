#!/usr/bin/env python
"""
Build the HTS benchmark and its frozen split (docs/hts_model_plan.md, sections 3, 4 and 7). NO MODELLING happens here.

Labels   positive = active in AID 2239 AND AID 2287; negative = inactive in AID 2239.
         Excluded (kept in data/processed/hts_excluded.csv with the reason): primary actives that failed confirmation, primary actives
         never retested, primary-inactive compounds that are active on retest.
Cleaning standardise (build_benchmark.standardize), drop duplicate structures (InChIKey connectivity block), drop compounds already in
         the ChEMBL benchmark (listed in hts_excluded.csv as 'in_chembl_benchmark').
Clusters positives: Butina on Morgan r2 / 2048 bits, distance cutoff --cluster-cutoff (default 0.6).
         negatives: a negative with Tanimoto >= (1 - cutoff) to a positive joins that positive's cluster (leakage guard); the others are grouped by
         Bemis-Murcko generic scaffold (scaffold groups larger than 200 are split into single compounds; acyclic compounds are single).
Split    whole clusters go to dev (60%) or locked (40%), balanced on positives; dev is divided into 5 grouped folds.
Annotate PAINS flag, W236L activity (AID 2558, fetched if missing), max Tanimoto to the ChEMBL potent actives.

Checks (fixed in the plan; a FAIL means change --cluster-cutoff BEFORE any modelling and log it):
  locked >= 100 positives and >= 20 positive clusters; every dev fold >= 40 positives;
  share of locked positives with max Tanimoto >= 0.7 to a dev positive <= 10%.

Writes data/processed/hts_split.csv and reports/hts_split_report.json (with the file's sha256). Refuses to overwrite an existing split
unless --overwrite is given (a frozen split must not change silently).
Usage: python scripts/build_hts_benchmark.py
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

from chem_utils import standardize
from common import DIRS, ensure_directories, make_session, sha256_file

RDLogger.DisableLog("rdApp.*")
SEED = 2026
DEV_FRACTION, N_DEV_FOLDS, SCAFFOLD_GROUP_CAP = 0.6, 5, 200


def assign(groups, n_buckets, fractions, rng):
    """groups: dict id -> (n_pos, n_neg). Greedy: groups with positives first (largest first), then negative-only groups."""
    pos_total = sum(p for p, _ in groups.values())
    neg_total = sum(n for _, n in groups.values())
    cur_pos, cur_neg = np.zeros(n_buckets), np.zeros(n_buckets)
    out = {}
    order = sorted(groups, key=lambda g: (-(groups[g][0] > 0), -groups[g][0], -groups[g][1], rng.random()))
    for g in order:
        p, n = groups[g]
        if p > 0:
            deficit = np.array(fractions) * pos_total - cur_pos
        else:
            deficit = np.array(fractions) * neg_total - cur_neg
        b = int(np.argmax(deficit + 1e-9 * rng.random(n_buckets)))
        out[g] = b
        cur_pos[b] += p
        cur_neg[b] += n
    return out


def fetch_2558(table):
    from download_pubchem_hts import cid_list, RAW  # cached lists; two small requests at most
    RAW.mkdir(parents=True, exist_ok=True)
    session = make_session("kcnq2-epilepsy-project (academic research)")
    act, ina = set(cid_list(session, 2558, "active")), set(cid_list(session, 2558, "inactive"))
    return np.where(table["cid"].isin(act), "active", np.where(table["cid"].isin(ina), "inactive", "untested"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cluster-cutoff", type=float, default=0.6)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-fetch-2558", action="store_true")
    args = ap.parse_args()
    ensure_directories()
    out_csv, out_json = DIRS["processed"] / "hts_split.csv", DIRS["reports"] / "hts_split_report.json"
    if out_csv.exists() and not args.overwrite:
        raise SystemExit(f"{out_csv} already exists. A frozen split must not change silently; use --overwrite only if you log why.")
    rng = np.random.default_rng(SEED)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # ------------------------------------------------------------ load, standardise, clean
    raw = pd.read_csv(DIRS["processed"] / "pubchem_hts_compounds.csv")
    mols = [standardize(s) for s in raw["smiles"]]
    ok = np.array([m is not None for m in mols])
    print(f"Read {len(raw)} HTS compounds; standardisation failures dropped: {int((~ok).sum())}")
    raw, mols = raw[ok].reset_index(drop=True), [m for m in mols if m is not None]
    raw["smiles_std"] = [Chem.MolToSmiles(m) for m in mols]
    raw["block"] = [Chem.MolToInchiKey(m).split("-")[0] for m in mols]
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    bench_mols = [Chem.MolFromSmiles(s) for s in bench["smiles"] if isinstance(s, str)]
    bench_blocks = {Chem.MolToInchiKey(m).split("-")[0] for m in bench_mols if m is not None}
    in_chembl = raw["block"].isin(bench_blocks)
    raw["is_act"] = raw["primary"].eq("active")
    raw = raw.sort_values("is_act", ascending=False, kind="stable").reset_index(drop=True)
    duplicate = raw["block"].duplicated(keep="first")

    def reason(row):
        if row["is_act"] and row["conf_2287"] == "inactive":
            return "failed_confirmation"
        if row["is_act"] and row["conf_2287"] == "untested":
            return "not_retested"
        if (not row["is_act"]) and row["conf_2287"] == "active":
            return "primary_inactive_but_confirmed"
        return ""
    raw["excluded"] = raw.apply(reason, axis=1)
    raw.loc[in_chembl, "excluded"] = raw.loc[in_chembl, "excluded"].where(raw.loc[in_chembl, "excluded"] != "", "in_chembl_benchmark")
    raw.loc[duplicate, "excluded"] = raw.loc[duplicate, "excluded"].where(raw.loc[duplicate, "excluded"] != "", "duplicate_structure")
    excl = raw[raw["excluded"] != ""]
    excl[["cid", "block", "smiles_std", "primary", "conf_2287", "excluded"]].to_csv(DIRS["processed"] / "hts_excluded.csv", index=False)
    print("Excluded:", excl["excluded"].value_counts().to_dict())
    use = raw[raw["excluded"] == ""].reset_index(drop=True)
    use["label"] = (use["is_act"] & use["conf_2287"].eq("active")).astype(int)
    print(f"Kept {len(use)} compounds: {int(use.label.sum())} positives, {int((use.label == 0).sum())} negatives")

    # ------------------------------------------------------------ fingerprints and clusters
    mols_use = [Chem.MolFromSmiles(s) for s in use["smiles_std"]]
    fps = [gen.GetFingerprint(m) for m in mols_use]
    pos = np.where(use.label == 1)[0]
    pos_fps = [fps[i] for i in pos]
    dist = []
    for i in range(1, len(pos)):
        dist.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(pos_fps[i], pos_fps[:i])))
    cluster = np.array([""] * len(use), dtype=object)
    for c, members in enumerate(Butina.ClusterData(dist, len(pos), args.cluster_cutoff, isDistData=True)):
        for m in members:
            cluster[pos[m]] = f"P{c}"
    sizes = pd.Series(cluster[pos]).value_counts()
    print(f"Positive clusters at distance {args.cluster_cutoff}: {len(sizes)} (singletons {int((sizes == 1).sum())}; largest {int(sizes.iloc[0])} = {sizes.iloc[0] / len(pos):.1%} of positives)")

    threshold = 1 - args.cluster_cutoff
    joined = 0
    scaffold = {}
    for i in np.where(use.label == 0)[0]:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], pos_fps))
        j = int(sims.argmax())
        if sims[j] >= threshold:
            cluster[i] = cluster[pos[j]]
            joined += 1
            continue
        try:
            scaf = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mols_use[i])))
        except Exception:  # noqa: BLE001
            scaf = ""
        scaffold[i] = scaf
    counts = pd.Series(list(scaffold.values())).value_counts()
    for i, scaf in scaffold.items():
        cluster[i] = f"S{scaf}" if scaf and counts[scaf] <= SCAFFOLD_GROUP_CAP else f"single{i}"
    print(f"Negatives joined to a positive cluster (Tanimoto >= {threshold:.2f}): {joined}")
    use["cluster"] = cluster

    # ------------------------------------------------------------ split
    grp = use.groupby("cluster").agg(n_pos=("label", "sum"), n_neg=("label", lambda s: int((s == 0).sum())))
    groups = {g: (int(r.n_pos), int(r.n_neg)) for g, r in grp.iterrows()}
    top = assign(groups, 2, [DEV_FRACTION, 1 - DEV_FRACTION], rng)
    use["split"] = use["cluster"].map(lambda g: "dev" if top[g] == 0 else "locked")
    dev_groups = {g: v for g, v in groups.items() if top[g] == 0}
    folds = assign(dev_groups, N_DEV_FOLDS, [1 / N_DEV_FOLDS] * N_DEV_FOLDS, rng)
    use["dev_fold"] = use["cluster"].map(lambda g: folds.get(g, -1))

    # ------------------------------------------------------------ annotations
    catalog_params = FilterCatalogParams()
    catalog_params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    catalog = FilterCatalog(catalog_params)
    use["pains"] = [int(catalog.HasMatch(m)) for m in mols_use]
    chembl_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in bench.loc[bench["class"] == "opener_potent", "smiles"]]
    use["maxsim_chembl_potent"] = [max(DataStructs.BulkTanimotoSimilarity(f, chembl_fps)) for f in fps]
    if "conf_2558" in use.columns:
        pass
    elif args.no_fetch_2558:
        use["conf_2558"] = "untested"
    else:
        try:
            use["conf_2558"] = fetch_2558(use)
        except Exception as exc:  # noqa: BLE001
            print(f"AID 2558 lists could not be fetched ({exc}); conf_2558 set to 'untested'.")
            use["conf_2558"] = "untested"

    # ------------------------------------------------------------ checks
    dev_pos = use[(use.split == "dev") & (use.label == 1)]
    lock_pos = use[(use.split == "locked") & (use.label == 1)]
    dev_pos_fps = [fps[i] for i in dev_pos.index]
    lock_max = np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], dev_pos_fps)) for i in lock_pos.index]) if len(dev_pos) else np.array([])
    use.loc[lock_pos.index, "maxsim_dev_positives"] = lock_max
    per_fold = dev_pos.groupby("dev_fold").size().reindex(range(N_DEV_FOLDS), fill_value=0)
    checks = {
        "locked_positives>=100": (len(lock_pos), len(lock_pos) >= 100),
        "locked_positive_clusters>=20": (int(lock_pos.cluster.nunique()), lock_pos.cluster.nunique() >= 20),
        "min_dev_fold_positives>=40": (int(per_fold.min()), per_fold.min() >= 40),
        "locked_positives_with_sim>=0.7_to_dev<=10%": (float((lock_max >= 0.7).mean()) if len(lock_max) else np.nan, bool(len(lock_max) and (lock_max >= 0.7).mean() <= 0.10)),
    }
    novel = int((lock_max < 0.3).sum()) if len(lock_max) else 0
    weights = use["weight"].where(use.label == 0, 1.0)
    prevalence = float(use.label.sum() / weights.sum())

    print("\n=== SPLIT SUMMARY ===")
    summary = use.groupby(["split", "dev_fold"]).agg(positives=("label", "sum"), negatives=("label", lambda s: int((s == 0).sum())), clusters=("cluster", "nunique"))
    print(summary.to_string())
    print(f"\nLocked positives: novel stratum (max Tanimoto to dev positives < 0.3): {novel}; analog stratum: {len(lock_pos) - novel}")
    print(f"PAINS-flagged: positives {use.loc[use.label == 1, 'pains'].mean():.1%}, negatives {use.loc[use.label == 0, 'pains'].mean():.1%}")
    print(f"W236L (AID 2558) among positives: {use.loc[use.label == 1, 'conf_2558'].value_counts().to_dict()}")
    print(f"True prevalence after reweighting: {prevalence:.3%} (average-precision chance level)")
    print("\n=== CHECKS (fixed in docs/hts_model_plan.md section 4) ===")
    for k, (value, passed) in checks.items():
        print(f"  {k}: {value if not isinstance(value, float) else round(value, 3)} -> {'PASS' if passed else 'FAIL'}")
    all_pass = all(p for _, p in checks.values())
    print("\nOVERALL:", "PASS: log the split hash in docs/experiment_log.md, then proceed." if all_pass else
          "FAIL: change --cluster-cutoff (and re-run with --overwrite) BEFORE any modelling; log the change.")

    keep_cols = ["cid", "block", "smiles_std", "label", "cluster", "split", "dev_fold", "weight", "pains", "conf_2558", "conf_2603", "maxsim_chembl_potent", "maxsim_dev_positives"]
    use[keep_cols].to_csv(out_csv, index=False)
    report = {"cluster_cutoff": args.cluster_cutoff, "seed": SEED, "n_positives": int(use.label.sum()), "n_negatives": int((use.label == 0).sum()),
              "positive_clusters": int(len(sizes)), "checks": {k: {"value": (None if isinstance(v, float) and np.isnan(v) else v), "pass": bool(p)} for k, (v, p) in checks.items()},
              "novel_stratum_locked": novel, "prevalence": prevalence, "all_checks_pass": bool(all_pass), "sha256": sha256_file(out_csv)}
    out_json.write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(f"\nSaved {out_csv}\n  sha256 {report['sha256']}\nSaved {out_json}")


if __name__ == "__main__":
    main()
