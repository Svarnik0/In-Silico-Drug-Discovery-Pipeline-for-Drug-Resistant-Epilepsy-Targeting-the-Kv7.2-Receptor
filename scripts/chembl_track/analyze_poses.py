"""
Step-3 pose analysis on ALREADY DOCKED poses (no new docking): six checks, with the decision rules written in advance.

Primary hypotheses (3, so the p-value threshold is 0.01 / 3 = 0.0033, a Bonferroni correction):
  H1  the best-scoring pose has a ligand N/O within 3.3 A of the SER B303 hydroxyl oxygen
  H2  the same for the TRP A236 indole nitrogen
  H3  a SITE-OCCUPANCY FILTER: only poses with >= 50% of ligand heavy atoms within 3.0 A of the crystal retigabine
      count when picking each compound's best-scoring pose
Everything else (control residues, continuous distances, subgroup splits) is descriptive.

Six checks
  1 matched sets      each active is compared with its OWN decoys (decoy_for), by a within-set permutation test
  2 carbonyl strata   the active is compared only with decoys that have the same carbonyl status (chemistry-style control)
  3 control residues  the identical criterion applied to every other pocket residue's polar atoms
  4 crystal ligand    does the 7CR2 crystal retigabine (and its redocked poses) actually meet the criteria?
  5 retigabine-like   does the effect live only in actives that resemble retigabine?
  6 site occupancy    on-site fraction / centroid distance / burial of top-scoring decoys vs actives; filtered-score AUC

Decision rules (also in docs/experiment_log.md)
  H1/H2 -> FOLLOW UP only if ALL hold: matched p <= 0.0033; the effect persists inside carbonyl-containing actives
           (matched AUC CI lower bound > 0.5); the target beats >= 90% of the other residues' controls; the crystal
           ligand meets the criterion. Otherwise STOP.
  H3    -> FOLLOW UP only if the filtered-score AUC >= 0.60, the matched p <= 0.0033, AND the paired improvement over
           the raw docking AUC has a 95% CI above 0. Otherwise STOP.

Protocol guard: only DEV folds (3, 4) can be analysed. Folds 0-2 are the locked test set; they need --unlock-test-folds,
which is logged to reports/test_fold_access.log.

Usage: python scripts/chembl_track/analyze_poses.py --site pore_7CR2
       (targets default to SER B303 OG and TRP A236 NE1:  --target NAME=CHAIN:RESNUM:ATOM)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import datetime as dt
import glob
import json
import re
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from common import DIRS, ensure_directories
from metrics import bootstrap_ci, paired_bootstrap_diff, roc_auc

RDLogger.DisableLog("rdApp.*")

ALPHA, N_PRIMARY = 0.01, 3
P_THRESHOLD = ALPHA / N_PRIMARY
DEV_FOLDS = [3, 4]
HB_CUTOFF = 3.3
ONSITE_DIST, ONSITE_MIN, COVER_DIST, BURIAL_RADIUS = 3.0, 0.5, 2.5, 4.5
DEFAULT_TARGETS = ["S303=B:303:OG", "W236=A:236:NE1"]
CARBONYL = Chem.MolFromSmarts("[CX3]=[OX1]")


# ----------------------------------------------------------------------------- parsing
def element_from_type(atom_type):
    t = atom_type.strip().upper()
    if t in ("H", "HD"):
        return "H"
    if t.startswith("CL"):
        return "CL"
    if t.startswith("BR"):
        return "BR"
    return "C" if t == "A" else (t[:1] if t else "")


def parse_poses(path):
    """Vina output PDBQT -> list of dict(score, xyz (heavy atoms), is_no (ligand N/O mask))."""
    poses, current = [], None

    def close(pose):
        if pose and pose["xyz"]:
            poses.append({"score": pose["score"], "xyz": np.array(pose["xyz"]), "is_no": np.array([e in ("N", "O") for e in pose["elem"]])})

    for line in open(path, errors="replace").read().splitlines():
        if line.startswith("MODEL"):
            current = {"score": np.nan, "xyz": [], "elem": []}
        elif line.startswith("REMARK VINA RESULT") and current is not None:
            current["score"] = float(line.split()[3])
        elif line.startswith(("ATOM", "HETATM")):
            if current is None:
                current = {"score": np.nan, "xyz": [], "elem": []}
            element = element_from_type(line[77:79])
            if element != "H":
                current["xyz"].append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                current["elem"].append(element)
        elif line.startswith("ENDMDL"):
            close(current)
            current = None
    close(current)
    return poses


def load_receptor(site):
    rows = []
    for line in (DIRS["docking_receptors"] / f"{site}_receptor.pdbqt").read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            element = element_from_type(line[77:79])
            if element != "H":
                rows.append((line[21], int(line[22:26]), line[17:20].strip(), line[12:16].strip(), element,
                             float(line[30:38]), float(line[38:46]), float(line[46:54])))
    table = pd.DataFrame(rows, columns=["chain", "resnum", "resname", "atom", "element", "x", "y", "z"])
    table["polar"] = table["element"].isin(["N", "O"]) & ~((table["resname"] == "PRO") & (table["atom"] == "N"))
    return table


def load_crystal_ligand(site):
    rows = []
    for line in (DIRS["docking_receptors"] / f"{site}_ligand_ref.pdb").read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            element = line[76:78].strip().upper() or "".join(c for c in line[12:16] if c.isalpha())[:1].upper()
            if element != "H":
                rows.append((element, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return pd.DataFrame(rows, columns=["element", "x", "y", "z"])


def min_distance(a, b):
    return float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).min()) if len(a) and len(b) else np.inf


# ----------------------------------------------------------------------------- statistics
def member_stats(values):
    """For each member of a matched set: mean over the OTHER members of [v_i > v_j] + 0.5 [v_i == v_j]."""
    v = np.asarray(values, dtype=float)
    c = (v[:, None] > v[None, :]) + 0.5 * (v[:, None] == v[None, :])
    np.fill_diagonal(c, 0.0)
    return c.sum(axis=1) / (len(v) - 1)


def matched_test(sets, values, group=None, n_perm=5000, n_boot=2000, seed=0):
    """Matched-set test. sets: list of (active_id, [decoy ids]); values: dict id -> number (higher = more active-like).
    If `group` (dict id -> label) is given, an active is only compared with decoys of the same label.
    Statistic = mean over sets of P(active beats a random decoy). Null: within each set the 'active' could be any member."""
    stats = []
    for active, decoys in sets:
        if not np.isfinite(values.get(active, np.nan)):
            continue
        if group is not None:
            decoys = [d for d in decoys if group.get(d) == group.get(active)]
        members = [values[active]] + [values[d] for d in decoys if np.isfinite(values.get(d, np.nan))]
        if len(members) >= 2:
            stats.append(member_stats(members))
    if len(stats) < 10:
        return {"n_sets": len(stats), "note": "fewer than 10 usable sets"}
    rng = np.random.default_rng(seed)
    observed = np.array([s[0] for s in stats])
    padded = np.full((len(stats), max(len(s) for s in stats)), np.nan)
    for i, s in enumerate(stats):
        padded[i, : len(s)] = s
    lengths = np.array([len(s) for s in stats])
    draws = rng.integers(0, lengths, size=(n_perm, len(stats)))
    null = padded[np.arange(len(stats))[None, :], draws].mean(axis=1)
    boot = [observed[rng.integers(0, len(observed), len(observed))].mean() for _ in range(n_boot)]
    return {"n_sets": len(stats), "mean_matched_auc": float(observed.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p_perm": float((1 + np.sum(null >= observed.mean())) / (n_perm + 1))}


def pooled_auc(df, column, kinds=("active", "decoy")):
    part = df[df["group"].isin(kinds) & df[column].notna()]
    y = (part["group"] == "active").to_numpy()
    if y.sum() < 5 or (~y).sum() < 5:
        return {"auc": np.nan}
    s = part[column].to_numpy()
    return {"auc": roc_auc(y, s), "ci95": list(bootstrap_ci(y, s, roc_auc, 1000))}


# ----------------------------------------------------------------------------- per-compound features
def analyse_compound(poses, rec, rec_tree, rec_xyz, targets, residues, crystal_xyz):
    out = {}
    top = poses[0]
    out["vina_top"] = top["score"]
    no = top["xyz"][top["is_no"]]
    for name, xyz in targets.items():
        out[f"d_{name}"] = min_distance(no, xyz)
    for key, xyz in residues.items():
        out[f"dres_{key}"] = min_distance(no, xyz)
    out["d_anypocket"] = min(out[f"dres_{k}"] for k in residues) if residues else np.inf

    def occupancy(pose):
        xyz = pose["xyz"]
        d = np.linalg.norm(xyz[:, None, :] - crystal_xyz[None, :, :], axis=2)
        return {"onsite": float((d.min(axis=1) <= ONSITE_DIST).mean()), "coverage": float((d.min(axis=0) <= COVER_DIST).mean()),
                "centroid_dist": float(np.linalg.norm(xyz.mean(axis=0) - crystal_xyz.mean(axis=0)))}

    occ = occupancy(top)
    out.update({"onsite_fraction": occ["onsite"], "coverage": occ["coverage"], "centroid_dist": occ["centroid_dist"],
                "burial": float(np.mean(rec_tree.query_ball_point(top["xyz"], r=BURIAL_RADIUS, return_length=True)))})
    out["vina_filtered"] = np.nan  # best-scoring pose that sits on the retigabine site
    for pose in poses:
        if occupancy(pose)["onsite"] >= ONSITE_MIN:
            out["vina_filtered"] = pose["score"]
            break
    return out


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", required=True)
    parser.add_argument("--scores-file", default=None, help="Score CSV filename in docking/results")
    parser.add_argument("--decoys-tag", default="_uncapped")
    parser.add_argument("--folds", nargs="+", type=int, default=DEV_FOLDS)
    parser.add_argument("--unlock-test-folds", action="store_true")
    parser.add_argument("--target", action="append", help="NAME=CHAIN:RESNUM:ATOM (default SER B303 OG and TRP A236 NE1)")
    parser.add_argument("--redock-ligand", default="retigabine")
    parser.add_argument("--n-perm", type=int, default=5000)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    ensure_directories()
    if set(args.folds) - set(DEV_FOLDS):
        if not args.unlock_test_folds:
            raise SystemExit("Folds 0-2 are the LOCKED TEST SET. Analyse them only with --unlock-test-folds, after the analysis is frozen.")
        with open(DIRS["reports"] / "test_fold_access.log", "a", encoding="utf-8") as log:
            log.write(f"{dt.datetime.now().isoformat(timespec='seconds')} folds {args.folds} {' '.join(sys.argv)}\n")
        print("WARNING: locked test folds are being used; this access has been logged.")

    box = json.loads((DIRS["docking_receptors"] / f"{args.site}_box.json").read_text(encoding="utf-8"))
    pockets = json.loads((DIRS["docking_receptors"] / f"pockets_{box['pdb_id']}.json").read_text(encoding="utf-8"))
    pocket = next(p for p in pockets if p["ligand"] == box["ligand"])
    rec = load_receptor(args.site)
    crystal = load_crystal_ligand(args.site)
    crystal_xyz = crystal[["x", "y", "z"]].to_numpy()
    rec_xyz = rec[["x", "y", "z"]].to_numpy()
    rec_tree = cKDTree(rec_xyz)

    targets = {}
    for spec in args.target or DEFAULT_TARGETS:
        name, rest = spec.split("=")
        chain, resnum, atom = rest.split(":")
        hit = rec[(rec.chain == chain) & (rec.resnum == int(resnum)) & (rec.atom == atom)]
        if hit.empty:
            raise SystemExit(f"Target atom {spec} not found in the receptor PDBQT.")
        targets[name] = hit[["x", "y", "z"]].to_numpy()
    residues = {}
    for item in pocket["contact_residues"]:
        chain, label = item.split(":")
        resnum = int(re.search(r"-?\d+$", label).group())
        polar = rec[(rec.chain == chain) & (rec.resnum == resnum) & rec.polar]
        if len(polar):
            residues[f"{chain}:{label}"] = polar[["x", "y", "z"]].to_numpy()

    # ---- assemble compounds
    scores_file = args.scores_file or f"{args.site}_scores.csv"
    scores = pd.read_csv(DIRS["docking_results"] / scores_file)
    scores = scores[(scores["status"] == "ok") & scores["fold"].isin(args.folds)].drop_duplicates("compound_id", keep="last")
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    decoys = pd.read_csv(DIRS["processed"] / f"kv7_decoys{args.decoys_tag}.csv")
    info = pd.concat([
        bench.rename(columns={"inchikey": "compound_id"})[["compound_id", "smiles"] + [c for c in ("cluster_id", "sim_to_retigabine") if c in bench]],
        decoys.rename(columns={"decoy_id": "compound_id"})[["compound_id", "smiles", "decoy_for"]]], ignore_index=True)
    df = scores.merge(info, on="compound_id", how="left")
    df["group"] = df["kind"].str.split(":").str[0]
    df["s_raw"] = -df["vina_score"]
    df["has_carbonyl"] = [bool(Chem.MolFromSmiles(s).HasSubstructMatch(CARBONYL)) if isinstance(s, str) and Chem.MolFromSmiles(s) else False for s in df["smiles"]]

    pose_dir = DIRS["docking_results"] / args.site / "poses"
    feats, missing = [], 0
    for cid in df["compound_id"]:
        path = pose_dir / f"{cid}.pdbqt"
        poses = parse_poses(path) if path.exists() else []
        if not poses:
            missing += 1
            feats.append({})
            continue
        feats.append(analyse_compound(poses, rec, rec_tree, rec_xyz, targets, residues, crystal_xyz))
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(feats)], axis=1)
    df = df[df["vina_top"].notna()].reset_index(drop=True)
    n_act, n_dec = int((df.group == "active").sum()), int((df.group == "decoy").sum())
    print(f"Folds {args.folds}: {len(df)} compounds with poses ({n_act} actives, {n_dec} decoys; {missing} without a pose file).")

    sets = [(a, list(df.loc[df["decoy_for"] == a, "compound_id"])) for a in df.loc[df.group == "active", "compound_id"]]
    carbonyl = dict(zip(df["compound_id"], df["has_carbonyl"]))
    results = {"folds": args.folds, "n_actives": n_act, "n_decoys": n_dec, "targets": {}, "controls": {}, "occupancy": {}}
    kw = {"n_perm": args.n_perm, "n_boot": args.n_boot}

    def binary(col):
        return {c: (1.0 if d <= HB_CUTOFF else 0.0) for c, d in zip(df["compound_id"], df[col])}

    def run(col, label, **extra):
        values = binary(col)
        df[f"hit_{label}"] = df["compound_id"].map(values)
        return values

    # ---- control residues (check 3)
    control_rows = []
    for key in list(residues) + ["anypocket"]:
        col = f"dres_{key}" if key != "anypocket" else "d_anypocket"
        values = binary(col)
        df[f"hit_{key}"] = df["compound_id"].map(values)
        m = matched_test(sets, values, **kw)
        control_rows.append({"control": key, "hit_rate_active": float(df.loc[df.group == "active", f"hit_{key}"].mean()),
                             "hit_rate_decoy": float(df.loc[df.group == "decoy", f"hit_{key}"].mean()),
                             "pooled_auc": pooled_auc(df, f"hit_{key}")["auc"], "matched_auc": m.get("mean_matched_auc"), "matched_p": m.get("p_perm")})
    controls = pd.DataFrame(control_rows).sort_values("matched_auc", ascending=False)
    results["controls"] = control_rows

    # ---- primary interaction hypotheses (checks 1, 2, 4, 5)
    verdicts = {}
    for name, xyz in targets.items():
        col = f"d_{name}"
        values = binary(col)
        df[f"hit_{name}"] = df["compound_id"].map(values)
        cont = {c: -min(d, 20.0) for c, d in zip(df["compound_id"], df[col])}
        res = {"hit_rate_active": float(df.loc[df.group == "active", f"hit_{name}"].mean()),
               "hit_rate_decoy": float(df.loc[df.group == "decoy", f"hit_{name}"].mean()),
               "pooled": pooled_auc(df, f"hit_{name}"), "matched": matched_test(sets, values, **kw),
               "matched_continuous": matched_test(sets, cont, **kw)}
        res["carbonyl_stratified"] = {}
        for status in (True, False):
            sub = [s for s in sets if carbonyl.get(s[0]) == status]
            res["carbonyl_stratified"][f"has_carbonyl={status}"] = matched_test(sub, values, group=carbonyl, **kw)
        own = [r for r in control_rows if name.lower() and r["control"] not in ("anypocket",)]
        # exclude the residue that contains the target atom itself
        chain_res = [k for k in residues if any(np.allclose(xyz[0], r) for r in residues[k])]
        others = [r for r in control_rows if r["control"] not in ("anypocket", *chain_res) and r["matched_auc"] is not None]
        target_auc = res["matched"].get("mean_matched_auc", np.nan)
        res["beats_fraction_of_other_residue_controls"] = float(np.mean([target_auc > r["matched_auc"] for r in others])) if others else np.nan
        # crystal ligand and its redocked poses (check 4)
        crystal_no = crystal[crystal.element.isin(["N", "O"])][["x", "y", "z"]].to_numpy()
        res["crystal_distance"] = min_distance(crystal_no, xyz)
        redock = []
        for f in sorted(glob.glob(str(DIRS["docking_results"] / "redocking" / f"{args.site}__{args.redock_ligand}__seed*_out.pdbqt"))):
            poses = parse_poses(f)
            if poses:
                redock.append({"file": f.split("\\")[-1].split("/")[-1], "top_pose_distance": min_distance(poses[0]["xyz"][poses[0]["is_no"]], xyz),
                               "best_of_top3": min(min_distance(p["xyz"][p["is_no"]], xyz) for p in poses[:3])})
        res["redocked_retigabine"] = redock
        # retigabine-like split (check 5)
        act = df[df.group == "active"]
        if "sim_to_retigabine" in act and act["sim_to_retigabine"].notna().sum() > 10:
            rho, p = spearmanr(act["sim_to_retigabine"], act[f"hit_{name}"])
            res["spearman_sim_vs_hit"] = {"rho": float(rho), "p": float(p)}
            bins = {"sim<0.2": act["sim_to_retigabine"] < 0.2, "0.2<=sim<0.3": (act["sim_to_retigabine"] >= 0.2) & (act["sim_to_retigabine"] < 0.3), "sim>=0.3": act["sim_to_retigabine"] >= 0.3}
            res["similarity_bins"] = {b: {"n_actives": int(m.sum()), **{k: v for k, v in matched_test([s for s in sets if s[0] in set(act.loc[m, "compound_id"])], values, **kw).items() if k in ("n_sets", "mean_matched_auc", "p_perm")}} for b, m in bins.items()}
        # verdict
        cs = res["carbonyl_stratified"]["has_carbonyl=True"]
        conds = {"matched_p<=0.0033": res["matched"].get("p_perm", 1) <= P_THRESHOLD,
                 "persists_in_carbonyl_actives": cs.get("ci95", [0, 0])[0] > 0.5 if "ci95" in cs else False,
                 "beats_>=90%_of_other_residue_controls": (res["beats_fraction_of_other_residue_controls"] >= 0.9) if others else False,
                 "crystal_ligand_meets_criterion": res["crystal_distance"] <= HB_CUTOFF}
        res["conditions"] = conds
        res["verdict"] = "FOLLOW UP" if all(conds.values()) else "STOP"
        results["targets"][name] = res
        verdicts[f"H({name})"] = res["verdict"]

    # ---- site occupancy (check 6) and H3
    act, dec = df[df.group == "active"], df[df.group == "decoy"]
    cut = df["s_raw"].quantile(0.95)
    top = df[df["s_raw"] >= cut]
    def summary(frame):
        return {k: [float(frame[k].mean()), float(frame[k].median())] for k in ("onsite_fraction", "coverage", "centroid_dist", "burial")} | {"n": int(len(frame)), "share_onsite_ge_0.5": float((frame["onsite_fraction"] >= ONSITE_MIN).mean())}
    occ = {"actives": summary(act), "decoys": summary(dec), "top5pct_all": summary(top),
           "top5pct_decoys": summary(top[top.group == "decoy"]) if (top.group == "decoy").any() else None,
           "top5pct_actives": summary(top[top.group == "active"]) if (top.group == "active").any() else None,
           "n_top5pct": int(len(top)), "top5pct_active_count": int((top.group == "active").sum())}
    rho, p = spearmanr(dec["s_raw"], dec["onsite_fraction"])
    occ["spearman_vina_score_vs_onsite_among_decoys"] = {"rho": float(rho), "p": float(p)}
    for stat, sign in (("onsite_fraction", 1), ("coverage", 1), ("centroid_dist", -1), ("burial", 1)):
        values = {c: sign * v for c, v in zip(df["compound_id"], df[stat])}
        occ[f"matched_{stat}"] = matched_test(sets, values, **kw)
    worst = df["s_raw"].min() - 1.0
    df["s_filtered"] = np.where(df["vina_filtered"].notna(), -df["vina_filtered"], worst)
    ok = df[df.group.isin(["active", "decoy"])]
    y = (ok.group == "active").to_numpy()
    raw_auc, filt_auc = roc_auc(y, ok["s_raw"].to_numpy()), roc_auc(y, ok["s_filtered"].to_numpy())
    diff, ci, _ = paired_bootstrap_diff(y, ok["s_filtered"].to_numpy(), ok["s_raw"].to_numpy(), roc_auc, args.n_boot)
    h3_matched = matched_test(sets, dict(zip(df["compound_id"], df["s_filtered"])), **kw)
    occ["filtered_score"] = {"raw_auc": raw_auc, "filtered_auc": filt_auc, "paired_difference": diff, "paired_ci95": list(ci),
                             "matched": h3_matched, "share_compounds_with_onsite_pose": float(df["vina_filtered"].notna().mean())}
    h3_conditions = {"filtered_auc>=0.60": filt_auc >= 0.60, "matched_p<=0.0033": h3_matched.get("p_perm", 1) <= P_THRESHOLD, "paired_improvement_CI_above_0": ci[0] > 0}
    occ["conditions"], occ["verdict"] = h3_conditions, "FOLLOW UP" if all(h3_conditions.values()) else "STOP"
    results["occupancy"], verdicts["H(site-occupancy filter)"] = occ, occ["verdict"]

    # ---- report
    def fmt(m):
        return f"{m['mean_matched_auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] p={m['p_perm']:.4f} ({m['n_sets']} sets)" if "mean_matched_auc" in m else f"n/a ({m.get('note')})"
    print(f"\nPrimary p-value threshold: {ALPHA}/{N_PRIMARY} = {P_THRESHOLD:.4f}. Matched AUC 0.5 = no effect.")
    for name, r in results["targets"].items():
        print(f"\n=== {name} (ligand N/O within {HB_CUTOFF} A of the target atom, best-scoring pose) ===")
        print(f"  hit rate: actives {r['hit_rate_active']:.1%}, decoys {r['hit_rate_decoy']:.1%} | pooled AUC {r['pooled']['auc']:.3f}")
        print("  1 matched sets:           ", fmt(r["matched"]))
        print("    (continuous distance):  ", fmt(r["matched_continuous"]))
        for k, v in r["carbonyl_stratified"].items():
            print(f"  2 {k:<22}", fmt(v))
        print(f"  3 beats {r['beats_fraction_of_other_residue_controls']:.0%} of the other residues' controls")
        print(f"  4 crystal ligand distance {r['crystal_distance']:.2f} A; redocked poses: " + (", ".join(f"{d['top_pose_distance']:.2f}/{d['best_of_top3']:.2f}" for d in r["redocked_retigabine"]) or "none found"))
        if "similarity_bins" in r:
            print(f"  5 Spearman(sim to retigabine, hit) = {r['spearman_sim_vs_hit']['rho']:.2f} (p={r['spearman_sim_vs_hit']['p']:.3f}); bins: " + "; ".join(f"{b}: n={v['n_actives']}, matched AUC {v.get('mean_matched_auc', float('nan')):.2f}" for b, v in r["similarity_bins"].items()))
        print("  conditions:", {k: bool(v) for k, v in r["conditions"].items()}, "->", r["verdict"])
    print("\n=== control residues (same criterion applied to every pocket residue; sorted by matched AUC) ===")
    print(controls.round(3).to_string(index=False))
    print("\n=== 6 site occupancy ===")
    for k in ("actives", "decoys", "top5pct_decoys", "top5pct_actives"):
        s = occ[k]
        if s:
            print(f"  {k:<16} n={s['n']:<5} on-site fraction {s['onsite_fraction'][0]:.2f}  centroid dist {s['centroid_dist'][0]:.1f} A  burial {s['burial'][0]:.1f}  share on-site(>=0.5) {s['share_onsite_ge_0.5']:.0%}")
    print(f"  top 5% by Vina score: {occ['n_top5pct']} compounds, {occ['top5pct_active_count']} actives; Spearman(score, on-site) among decoys {occ['spearman_vina_score_vs_onsite_among_decoys']['rho']:.2f}")
    f = occ["filtered_score"]
    print(f"  raw AUC {f['raw_auc']:.3f} -> filtered AUC {f['filtered_auc']:.3f}; paired difference {f['paired_difference']:+.3f} CI [{f['paired_ci95'][0]:+.3f}, {f['paired_ci95'][1]:+.3f}]; matched: {fmt(f['matched'])}")
    print("  conditions:", {k: bool(v) for k, v in occ["conditions"].items()}, "->", occ["verdict"])
    print("\n=== VERDICTS (pre-declared rules) ===")
    for k, v in verdicts.items():
        print(f"  {k}: {v}")
    print("\nThese are DEV-fold results. A FOLLOW UP only authorises freezing that single criterion and docking folds 0-2; "
          "it is not evidence by itself. Log this run in docs/experiment_log.md.")

    out_json = DIRS["reports"] / f"pose_analysis_{args.site}.json"
    out_json.write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    df.drop(columns=["smiles"]).to_csv(DIRS["reports"] / f"pose_analysis_{args.site}_compounds.csv", index=False)
    controls.to_csv(DIRS["reports"] / f"pose_analysis_{args.site}_controls.csv", index=False)
    print("Saved", out_json)


if __name__ == "__main__":
    main()
