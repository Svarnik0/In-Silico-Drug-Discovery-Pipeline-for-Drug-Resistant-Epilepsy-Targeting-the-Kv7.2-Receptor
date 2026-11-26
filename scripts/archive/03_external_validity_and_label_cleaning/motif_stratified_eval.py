#!/usr/bin/env python
"""
E61 (declared in docs/experiment_log.md BEFORE this script is run): does C2 depend on a carbonyl-amide MOTIF (amide / urea / carbamate), and does that explain the difference between the patents and ChEMBL?
Hypothesis (mine, from E57/E59): the patent positives are almost all lipophilic amides or ureas, C2 may reward that motif, and the diverse ChEMBL openers include many compounds without it.
Motif: SMARTS [NX3][CX3](=[OX1]) (amides, ureas, carbamates, imides, lactams; sulfonamides excluded). Secondary, descriptive: any carbonyl [CX3]=[OX1].
Groups: 'patents' = icagen + s2 + s3 + s5a + s5b new positives (series = Butina 0.50 within each set); 'chembl' = the unique opener_potent compounds of reports/chembl_audit_rows.csv (series = Butina 0.50);
'chembl_far' = the subset of those with max Tanimoto < 0.40 to the dev HTS positives (descriptive, same decoys as chembl).
Strata: motif present (A) / absent (N). Decoys are matched WITHIN the stratum: only pool molecules with the same motif status are eligible (pool = unused AID 2239 inactives + locked-split negatives),
8 z-scored properties, hardest positive first, up to 50 nearest unused per positive (disjoint). C2 fitted on the dev rows only (as angelini_eval.py); locked rows unused; nothing new is trained.
Matching check (declared, per group and stratum): B0 plain AUC <= 0.58, else that cell has NO VERDICT.
Readings (declared):
 R1 patents, motif stratum: SURVIVES WITHIN MOTIF if matching ok AND C2 cw-AUC >= 0.60 AND series-bootstrap lower bound > 0.5; COLLAPSES if C2 < 0.55; otherwise INCONCLUSIVE; < 2 series: no verdict.
 R2 chembl: MOTIF-DEPENDENT if both strata have >= 10 compounds and >= 3 series, matching ok in both, C2(A) - C2(N) >= 0.10 and the unpaired series-bootstrap lower bound > 0; otherwise NOT SHOWN
    (no verdict where a cell fails its checks).
 R3 generic motif preference of C2: plain AUC of C2 separating pool molecules WITH the motif from pool molecules WITHOUT it: GENERIC PREFERENCE if >= 0.60 or <= 0.40, else none.
Every statement carries: patents from a few companies, analogues correlated, few series per cell.
Usage: python scripts/motif_stratified_eval.py [--workers 4] [--n-boot 3000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from angelini_eval import FILES, load
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
AMIDE = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
CARB = Chem.MolFromSmarts("[CX3]=[OX1]")


def flag(smiles, patt):
    return np.array([Chem.MolFromSmiles(s).HasSubstructMatch(patt) for s in smiles])


def cw_ci(v, labels, n_boot, rng):
    idx = np.arange(len(v))
    m = cw_mean(v, labels, idx)
    lo, hi = boot(v, labels, idx, n_boot, rng)
    return m, lo, hi


def diff_ci(va, la, vn, ln, n_boot, rng):
    """unpaired series bootstrap of cw(A) - cw(N)"""
    pa = {c: va[la == c].mean() for c in np.unique(la)}
    pn = {c: vn[ln == c].mean() for c in np.unique(ln)}
    ka, kn = list(pa), list(pn)
    d = [np.mean([pa[c] for c in rng.choice(ka, len(ka))]) - np.mean([pn[c] for c in rng.choice(kn, len(kn))]) for _ in range(n_boot)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=3000)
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

    sets = {}
    ic = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(ic, "source"), col(ic, "smiles", "bindingdb_smiles", "smiles_std")
    ic = ic[ic[src].isin(PASSED)]
    if "new_positive" in ic.columns:
        ic = ic[ic["new_positive"].str.lower().isin(["true", "1", "yes"])]
    sets["icagen"] = list(ic[ic[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    for n, f in [("s2", "e54_source2_parsed_novel.csv")] + list(FILES.items()):
        if (R / f).exists():
            sets[n] = load(R / f)
        else:
            print(f"SKIPPED set {n}: {f} not found")
    bm = pd.read_csv(R / "chembl_audit_rows.csv")
    ik = "inchikey" if "inchikey" in bm.columns else "ik"
    ch = bm[bm["class"] == "opener_potent"].drop_duplicates(ik)
    ch_smi = [s for s in ch["smiles"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]

    pos, group, setname = [], [], []
    for n, lst in sets.items():
        pos += lst
        group += ["patents"] * len(lst)
        setname += [n] * len(lst)
    pos += ch_smi
    group += ["chembl"] * len(ch_smi)
    setname += ["chembl"] * len(ch_smi)
    group, setname = np.array(group), np.array(setname)
    print("Positives: " + ", ".join(f"{n} {int((setname == n).sum())}" for n in dict.fromkeys(setname)))
    labels, off = np.zeros(len(pos), int), 0
    for n in dict.fromkeys(setname):
        idx = np.where(setname == n)[0]
        lab, _ = butina([pos[i] for i in idx])
        labels[idx] = lab + off
        off += int(lab.max()) + 1
    motif, anyco = flag(pos, AMIDE), flag(pos, CARB)

    hts_pos = [s for s in dev.loc[dev["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    hfp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in hts_pos]
    maxsim = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), hfp)) for s in pos])

    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        mol = standardize(s)
        if mol is not None:
            pool.append(Chem.MolToSmiles(mol))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pmotif = flag(pool, AMIDE)
    print(f"pool {len(pool)}: motif present {pmotif.sum()} ({pmotif.mean():.2f}); positives with the motif: " +
          ", ".join(f"{g} {motif[group == g].mean():.2f}" for g in ["patents", "chembl"]) +
          "; per set: " + ", ".join(f"{n} {motif[setname == n].mean():.2f}" for n in dict.fromkeys(setname)))

    pp, pm_all = props(pos), props(pool)
    sc = StandardScaler().fit(np.vstack([pp, pm_all]))
    zp, zm = sc.transform(pp), sc.transform(pm_all)
    used = np.zeros(len(pool), bool)
    own = {}
    for g in ["patents", "chembl"]:
        for st in [True, False]:
            members = np.where((group == g) & (motif == st))[0]
            elig = np.where(pmotif == st)[0]
            if len(members) == 0:
                continue
            k = min(50, max(1, len(elig) // (2 * len(members))))
            nnd = np.array([np.linalg.norm(zm[elig] - zp[i], axis=1).min() for i in members])
            for j in np.argsort(-nnd):
                i = members[j]
                d = np.linalg.norm(zm[elig] - zp[i], axis=1)
                d[used[elig]] = np.inf
                pick = elig[np.argsort(d)[:k]]
                used[pick] = True
                own[int(i)] = pick
            print(f"matched {g} / motif {'yes' if st else 'no'}: {len(members)} positives, {k} decoys each")

    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b_pos, b_dec = b0m.decision_function(scal.transform(pp)), b0m.decision_function(scal.transform(pm_all))
    pc_, pd_ = compute_features(pos, a.workers)
    mc_, md_ = compute_features(pool, a.workers)
    model = fit(X, y, par)
    c_pos, c_dec = model.predict_proba(matrix(pc_, pd_, keep))[:, 1], model.predict_proba(matrix(mc_, md_, keep))[:, 1]

    c2 = np.full(len(pos), np.nan)
    bb = np.full(len(pos), np.nan)
    for i, d in own.items():
        c2[i], bb[i] = share(c_pos[i], c_dec[d]), share(b_pos[i], b_dec[d])

    print(f"\n{'cell':34s}{'n':>5s}{'series':>7s}{'B0 plain':>9s}{'match':>6s}{'C2 cw-AUC':>11s}{'95% CI':>17s}{'C2-B0':>8s}")
    cells, out = {}, {}

    def cell(name, mask):
        idx = np.where(mask & ~np.isnan(c2))[0]
        if len(idx) < 3:
            print(f"{name:34s}{len(idx):5d}   too few")
            return None
        lab = labels[idx]
        ns = len(np.unique(lab))
        if ns < 2:
            print(f"{name:34s}{len(idx):5d}{ns:7d}   too few series")
            return None
        v, b = c2[idx], bb[idx]
        m, lo, hi = cw_ci(v, lab, a.n_boot, rng)
        bm_ = cw_mean(b, lab, np.arange(len(b)))
        ok = b.mean() <= 0.58
        print(f"{name:34s}{len(idx):5d}{ns:7d}{b.mean():9.3f}{'ok' if ok else 'FAIL':>6s}{m:11.3f}   [{lo:5.3f},{hi:5.3f}]{m - bm_:+8.3f}")
        cells[name] = {"v": v, "lab": lab, "ok": ok, "n": len(idx), "ns": ns, "m": m, "lo": lo, "hi": hi}
        out[name] = {"n": int(len(idx)), "series": ns, "b0_plain": float(b.mean()), "match_ok": bool(ok), "c2": m, "ci": [lo, hi], "b0": bm_}
        return cells[name]

    for g in ["patents", "chembl"]:
        cell(f"{g} / motif present", (group == g) & motif)
        cell(f"{g} / motif absent", (group == g) & ~motif)
    for n in dict.fromkeys(setname):
        if n != "chembl":
            cell(f"  set {n} / motif present", (setname == n) & motif)
    cell("chembl_far (<0.40) / motif present", (group == "chembl") & (maxsim < 0.40) & motif)
    cell("chembl_far (<0.40) / motif absent", (group == "chembl") & (maxsim < 0.40) & ~motif)
    print(f"\nShare of positives with the motif: patents {motif[group == 'patents'].mean():.2f}; chembl {motif[group == 'chembl'].mean():.2f}; "
          f"with any carbonyl: patents {anyco[group == 'patents'].mean():.2f}; chembl {anyco[group == 'chembl'].mean():.2f}")

    print("\n== DECLARED READINGS ==")
    pa, pn = cells.get("patents / motif present"), cells.get("patents / motif absent")
    if pa is None or not pa["ok"]:
        r1 = "NO VERDICT (cell missing or matching failed)"
    else:
        r1 = "SURVIVES WITHIN MOTIF" if (pa["m"] >= 0.60 and pa["lo"] > 0.5) else "COLLAPSES" if pa["m"] < 0.55 else "INCONCLUSIVE"
    print(f"R1 patents, motif stratum: {r1}")
    ca, cn = cells.get("chembl / motif present"), cells.get("chembl / motif absent")
    if ca is None or cn is None or not (ca["ok"] and cn["ok"]) or min(ca["n"], cn["n"]) < 10 or min(ca["ns"], cn["ns"]) < 3:
        r2 = "NO VERDICT (a stratum is missing, too small, has < 3 series or failed the matching check)"
        dlo = dhi = float("nan")
        dd = float("nan")
    else:
        dd = ca["m"] - cn["m"]
        dlo, dhi = diff_ci(ca["v"], ca["lab"], cn["v"], cn["lab"], a.n_boot, rng)
        r2 = "MOTIF-DEPENDENT" if (dd >= 0.10 and dlo > 0) else "NOT SHOWN"
        print(f"   chembl C2(motif) - C2(no motif) = {dd:+.3f} [{dlo:+.3f}, {dhi:+.3f}]")
    print(f"R2 chembl: {r2}")
    auc_pool = roc_auc_score(pmotif.astype(int), c_dec)
    r3 = "GENERIC PREFERENCE" if (auc_pool >= 0.60 or auc_pool <= 0.40) else "none"
    print(f"R3 C2 on the pool, motif vs no motif: AUC {auc_pool:.3f} -> {r3}")
    print("(patents from a few companies; analogues correlated; few series per cell)")
    out.update({"R1": r1, "R2": r2, "R3": r3, "pool_motif_auc": float(auc_pool), "motif_share": {g: float(motif[group == g].mean()) for g in ["patents", "chembl"]}})
    (R / "motif_stratified_eval.json").write_text(json.dumps(out, indent=2, default=float))
    pd.DataFrame({"set": setname, "smiles": pos, "series": labels, "motif": motif, "any_carbonyl": anyco, "max_sim_hts": maxsim, "c2_share": c2, "b0_share": bb}).to_csv(R / "motif_stratified_positives.csv", index=False)
    print("Saved reports/motif_stratified_eval.json and reports/motif_stratified_positives.csv")


if __name__ == "__main__":
    main()
