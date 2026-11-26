#!/usr/bin/env python
"""
E204 (declared in docs/experiment_log.md BEFORE it is run): SIMILARITY PRE-SCREEN of the newly extracted sets against the E197 training pool. Trains nothing, scores nothing with W or C; it only measures how far each new set lies from the pool.
Sets: E199 Lundbeck US10590067 and E200 Icagen/Roche US20240316020 (CANDIDATE unseen families, must stay out of every pool), plus E201/E202 Biohaven and E203 NeuroSearch for context (E201/E202 are siblings of E192; E203 has 3 compounds).
Per set: n, unique structures, max Morgan Tanimoto (same fingerprint as E198) of each compound to the whole pool (models\\c_production.joblib), median and quartiles, shares IN (>= 0.55), BORDER (0.40-0.55), OUT (< 0.40) and >= 0.70, the same against the dev HTS positives, and the number of Butina 0.60 chemotype groups.
Reference: the same statistics for each of the 23 E196 families against the REST of the pool (compounds of other families only), next to the logged E196 bagged-W cw-AUC (Wb) of that family. Spearman between the family median similarity and Wb is printed (descriptive: it says whether low similarity goes with a weak W).
Declared reading: a new set is called W-WEAK CANDIDATE if (a) its median max-similarity to the pool is <= the median of the median similarities of the 8 E196 informative families (Wb < 0.90) AND (b) its BORDER+OUT share is >= 0.50. If both E199 and E200 qualify both get a scoring run; if one, that one; if neither, no W-weakness test is declared for them (they remain usable as a recall check only). No gate on W or C, no claim of performance. Nothing here changes the pool.
Usage: python scripts\\e204_prescreen_new_sets.py     (needs E197 to have run; the five e199-e203 rows csv files in reports\\ or processed\\)
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.ML.Cluster import Butina
from scipy.stats import spearmanr

from chem_utils import standardize
from common import DIRS, ensure_directories
from icagen_eval import MG

RDLogger.DisableLog("rdApp.*")
IN_T, OUT_T = 0.55, 0.40
SETS = {"E199_Lundbeck": ("e199_lundbeck_us10590067_rows.csv", "CANDIDATE"),
        "E200_IcagenRoche": ("e200_icagen_roche_us20240316020_rows.csv", "CANDIDATE"),
        "E201_Biohaven164536": ("e201_biohaven_wo2023164536_rows.csv", "sibling of E192"),
        "E202_Biohaven164538": ("e202_biohaven_wo2023164538_rows.csv", "sibling of E192"),
        "E203_NeuroSearch": ("e203_neurosearch_us8178544_rows.csv", "3 compounds"),
        "E207_Ono": ("e207_ono_us10196358_rows.csv", "CANDIDATE"),
        "E208_Biohaven_benzimidazole": ("e208_biohaven_us12351559_rows.csv", "CANDIDATE")}
# E196 bagged-W cw-AUC per family (fixed from the logged E196 run; informative = Wb < 0.90)
WB = {"Angelini": .991, "Icagen": .944, "Knopp": .709, "LOCKED_Biohaven2023": .998, "LOCKED_Biohaven2023b": .804, "LOCKED_Hansoh2024": .997, "LOCKED_Legacy": .872,
      "LOCKED_Valeant2008": 1.0, "SMALL_POOLED": 1.0, "Simcere2014": 1.0, "chembl_g0": .724, "chembl_g1": 1.0, "chembl_g2": .866, "chembl_g3": .976, "chembl_g4": .999,
      "chembl_g5": .993, "chembl_g6": .728, "chembl_g7": .924, "chembl_g8": .989, "chembl_small": .834, "paper_BOCK2019_CMC14_952": .960, "paper_HN37_JMC64_5816": .938,
      "paper_OSTACOLO2020_JMC63_163": .642}


def find(name, dirs):
    for d in dirs:
        p = d / name
        if p.exists():
            return p
    raise SystemExit(f"{name} not found in {[str(d) for d in dirs]}")


def fps_of(smiles):
    out = []
    for s_ in smiles:
        m_ = standardize(s_) if isinstance(s_, str) else None
        out.append(MG.GetFingerprint(m_) if m_ is not None else None)
    return out


def maxsim(fps, ref):
    return np.array([max(DataStructs.BulkTanimotoSimilarity(f_, ref)) if f_ is not None else np.nan for f_ in fps])


def groups(fps, cut=0.60):
    ok = [f_ for f_ in fps if f_ is not None]
    n = len(ok)
    if n < 2:
        return n
    d = []
    for i in range(1, n):
        d += [1 - x for x in DataStructs.BulkTanimotoSimilarity(ok[i], ok[:i])]
    return len(Butina.ClusterData(d, n, 1 - cut, isDistData=True))


def stats(ms):
    ms = ms[np.isfinite(ms)]
    return dict(n=len(ms), median=float(np.median(ms)), q25=float(np.percentile(ms, 25)), q75=float(np.percentile(ms, 75)), share_IN=float((ms >= IN_T).mean()),
                share_BORDER=float(((ms >= OUT_T) & (ms < IN_T)).mean()), share_OUT=float((ms < OUT_T).mean()), share_ge70=float((ms >= 0.70).mean()))


def main():
    ensure_directories()
    import joblib
    P, R = DIRS["processed"], DIRS["reports"]
    mp = R.parent / "models" / "c_production.joblib"
    if not mp.exists():
        raise SystemExit("models\\c_production.joblib not found: run scripts\\e197_production_wc.py first")
    M = joblib.load(mp)
    pool, famv = list(M["pool"]), np.array(M["famv"])
    pfp = fps_of(pool)
    keep = [i for i, f_ in enumerate(pfp) if f_ is not None]
    pfp = [pfp[i] for i in keep]
    famv = famv[keep]
    dpos = [f_ for f_ in fps_of([s_ for s_ in M["dpos_smiles"] if isinstance(s_, str)]) if f_ is not None]
    print(f"pool {len(pfp)} compounds in {len(set(famv))} families; dev HTS positives {len(dpos)}\n")

    # reference: each family against the rest of the pool
    ref = []
    for f_ in sorted(set(famv)):
        ids = np.where(famv == f_)[0]
        oth = [pfp[i] for i in np.where(famv != f_)[0]]
        s_ = stats(maxsim([pfp[i] for i in ids], oth))
        s_.update(family=f_, Wb=WB.get(f_, np.nan), groups=groups([pfp[i] for i in ids]))
        ref.append(s_)
    ref = pd.DataFrame(ref)
    inf = ref[ref["Wb"] < 0.90]
    thr = float(inf["median"].median())
    ok = ref.dropna(subset=["Wb"])
    rho = spearmanr(ok["median"], ok["Wb"])[0]
    print("REFERENCE: each family vs the rest of the pool (median max-sim, shares, E196 Wb)")
    print(ref[["family", "n", "groups", "median", "q25", "q75", "share_IN", "share_BORDER", "share_OUT", "share_ge70", "Wb"]].round(3).sort_values("median").to_string(index=False))
    print(f"\nSpearman(family median similarity, Wb) over {len(ok)} families: {rho:+.3f}")
    print(f"median of the medians of the {len(inf)} informative families (Wb < 0.90): {thr:.3f}  <- threshold (a)\n")

    rows = []
    for k_, (fn, role) in SETS.items():
        df = pd.read_csv(find(fn, [R, P, R.parent / "data", R.parent]))
        fp = fps_of(list(df["smiles"]))
        s_ = stats(maxsim(fp, pfp))
        h_ = stats(maxsim(fp, dpos))
        uniq = len({k[:14] for k in df["inchikey"]}) if "inchikey" in df else np.nan
        s_.update(set=k_, role=role, rows=len(df), unique=uniq, groups=groups(fp), median_vs_HTS=h_["median"], share_ge70_HTS=h_["share_ge70"])
        s_["cand_a"] = s_["median"] <= thr
        s_["cand_b"] = (s_["share_BORDER"] + s_["share_OUT"]) >= 0.50
        s_["W_WEAK_CANDIDATE"] = bool(s_["cand_a"] and s_["cand_b"])
        rows.append(s_)
    S = pd.DataFrame(rows)
    print("NEW SETS vs the training pool")
    print(S[["set", "role", "rows", "unique", "groups", "median", "q25", "q75", "share_IN", "share_BORDER", "share_OUT", "share_ge70", "median_vs_HTS", "W_WEAK_CANDIDATE"]].round(3).to_string(index=False))
    for r_ in rows:
        if r_["role"] == "CANDIDATE":
            print(f"\n{r_['set']}: (a) median {r_['median']:.3f} <= {thr:.3f}: {r_['cand_a']}; (b) BORDER+OUT {r_['share_BORDER'] + r_['share_OUT']:.2f} >= 0.50: {r_['cand_b']} -> W_WEAK_CANDIDATE {r_['W_WEAK_CANDIDATE']}")
    cand = [r_["set"] for r_ in rows if r_["role"] == "CANDIDATE" and r_["W_WEAK_CANDIDATE"]]
    print("\nREADING (as declared): " + (f"scoring run to be declared for: {', '.join(cand)}" if cand else "neither candidate meets both conditions: no W-weakness test is declared for them (recall check only)"))
    ref.to_csv(R / "e204_reference_families.csv", index=False)
    S.to_csv(R / "e204_new_sets.csv", index=False)
    (R / "e204_result.json").write_text(json.dumps(dict(threshold=thr, spearman=float(rho), candidates=cand), indent=1))
    print("wrote reports\\e204_reference_families.csv, e204_new_sets.csv, e204_result.json")


if __name__ == "__main__":
    main()
