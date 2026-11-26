#!/usr/bin/env python
"""
E225 (declared in docs/experiment_log.md BEFORE it is run): DOES THE GAIN OF A LEARNED MODEL OVER LOGP DEPEND ON HOW CLOSE A SERIES IS TO THE TRAINING CHEMISTRY? Existing numbers only: no new docking, no new model, nothing adopted, no gate moves.
Origin of the hypothesis (disclosed): E223b (Qian 2024 flupirtine analogues) was the first series where a learned arm beat logP (S_A 0.758 vs LOGP 0.347); I explained it post hoc by closeness to the training chemistry (retigabine-type series). A hypothesis born from one series must not be tested on that series, so the PRIMARY test uses only the 11 retrospective series of E222 and Qian is a check.
Per series: PROXIMITY = median over the series' compounds (A and I) of the maximum Morgan (radius 2, 2048 bits) Tanimoto similarity to the compounds of the OTHER training series (all series with >= 1 A and >= 1 I after the E216 cleaning, minus the series itself; for Qian: all 18 training series). GAIN_ORD = within-series AUC of S_ORD minus that of LOGP; GAIN_A = S_A minus LOGP (both from reports\\e222_part1_loso.csv, leave-one-series-out, for the 11 series; from reports\\e223b_result.json for Qian).
Primary test (declared): Spearman correlation across the 11 retrospective series between PROXIMITY and GAIN_ORD (S_ORD is one fixed arm, no choice of the better arm), bootstrap over series 5,000 (pairs resampled; undefined draws skipped). Reading: SIMILARITY EXPLAINS THE GAIN if rho >= 0.50 and the lower bound > 0; REVERSED if rho <= -0.30 and the upper bound < 0; otherwise NOT SHOWN. Secondary (descriptive, no gate): the same with GAIN_A; rho between PROXIMITY and the LOGP AUC alone (does logP weaken near the training chemistry); mean GAIN_ORD in the 5 series above and the 6 below the median proximity; the 12-series rho including Qian; PROXIMITY of Qian relative to the 11 (rank) and its GAIN.
Predictions (mine, blind to the numbers; I have not computed proximity): NOT SHOWN 65 %, SIMILARITY EXPLAINS 25 %, REVERSED 10 %; Qian has the highest or second-highest proximity of the 12 (60 %); rho(PROXIMITY, LOGP AUC) < 0 (55 %).
Caveats: 11 series (power: rho = 0.5 over 11 pairs has a lower bound near 0 only at best; a SUPPORTED reading needs a strong relation); per-series AUCs have noise of about +/-0.1 and the gain is a difference of two noisy AUCs; PROXIMITY is a single similarity summary and correlates with series size and with whether a company has several patents in the pool (the Biohaven series have near siblings in the training data); the three Biohaven 2023 series are correlated. A SUPPORTED reading would justify declaring a prospective test; it would not justify using the rule.
Usage: python scripts\\e225_similarity_vs_gain.py      (needs reports\\all_extractions_combined.csv, e222_part1_loso.csv, e223b_result.json)
"""
from __future__ import annotations
import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr

from chem_utils import standardize
from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
ORD = {"I": 0, "G": 1, "A": 2}
MERGE = {"AMATO2011_T1": "AMATO2011", "AMATO2011_T2": "AMATO2011", "AMATO2011_T3": "AMATO2011", "ML213_2011_T1": "ML213_2011", "ML213_2011_T2": "ML213_2011", "BIOHAVEN_WO2023164538": "BIOHAVEN_WO2023164536"}
MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
QIAN = [("Nc1ccc(OCc2ccc(F)cc2)nc1" + t) for t in ("NC(=O)OCC", "NC(C)=O", "NC(=O)CC", "NC(=O)C(C)C", "NC(=O)C1CCCCC1", "NC(=O)C1CCCC1", "NC(=O)c1ccccc1", "N1CCCC1=O")] + [
    "Nc1ccc(OCc2ccc(OC)cc2)nc1NC(C)=O", "Nc1ccc(OCc2cccc(OC)c2)nc1NC(C)=O", "Nc1ccc(OCc2ccc(C(F)(F)F)cc2)nc1NC(C)=O", "Nc1ccc(OCc2ccc(Cl)c(Cl)c2)nc1NC(C)=O",
    "Nc1ccc(OCc2ccncc2)nc1NC(C)=O", "Nc1ccc(OCc2ccc3OCOc3c2)nc1NC(C)=O", "Nc1ccc(OCc2cccc3ccccc23)nc1NC(C)=O", "Nc1ccc(OCc2ccc3ccccc3c2)nc1NC(C)=O",
    "Nc1ccc(OCc2ccc(-c3ccccc3)cc2)nc1NC(C)=O", "Nc1ccc(OCCc2ccc(F)cc2)nc1NC(C)=O", "Nc1ccc(OC(C)c2ccc(F)cc2)nc1NC(C)=O", "CC(=O)Nc1ccc(OCc2ccc(F)cc2)nc1NC(C)=O",
    "CCOC(=O)Nc1ccc(OCc2ccc(F)cc2)nc1NC(C)=O", "Nc1ccc(OCc2ccc(F)cc2)cc1NC(C)=O", "Nc1ccc(OCc2ccc(F)cc2)cc1NC(=O)C1CC1", "Nc1ccc(OCc2ccc(F)cc2)cc1NC(=O)c1ccccc1"]


def boot_rho(x, y, rng, n):
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = []
    for _ in range(n):
        ix = rng.choice(len(x), len(x))
        if len(np.unique(x[ix])) < 3 or len(np.unique(y[ix])) < 3:
            continue
        out.append(spearmanr(x[ix], y[ix])[0])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e225_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e225_result.json exists: E225 already ran (--force-rescore needs a logged reason)")
    raw0 = pd.read_csv(R / "all_extractions_combined.csv", dtype=str, keep_default_na=False)
    raw0["series"] = raw0["source"].map(lambda s_: MERGE.get(s_, s_))
    raw = raw0[raw0["label"].isin(ORD) & (raw0["source"] != "KNOPP_US9481653")]
    recs = []
    for sr, lb, s_ in zip(raw["series"], raw["label"], raw["smiles"]):
        m_ = standardize(s_)
        if m_ is not None:
            recs.append((sr, lb, Chem.MolToSmiles(m_), MolToInchiKey(m_)[:14]))
    d = pd.DataFrame(recs, columns=["series", "label", "smiles", "key"])
    size = d.groupby("series").size()
    owner = d.assign(sz=d["series"].map(size)).sort_values("sz", ascending=False).drop_duplicates("key").set_index("key")["series"]
    d = d[d["series"] == d["key"].map(owner)]
    ls = d.groupby(["series", "key"])["label"].agg(lambda x: set(x))
    conf = {(s_, k_) for (s_, k_), v_ in ls.items() if len(v_) > 1}
    d = d[[(s_, k_) not in conf for s_, k_ in zip(d["series"], d["key"])]].drop_duplicates(["series", "key"]).reset_index(drop=True)
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    trn = sorted(cnt.index[(cnt.get("A", 0) >= 1) & (cnt.get("I", 0) >= 1)])
    d = d[d["series"].isin(trn)].reset_index(drop=True)
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in d["smiles"]]
    ser = d["series"].to_numpy()
    t = pd.read_csv(R / "e222_part1_loso.csv", index_col=0)
    prox = {}
    for s_ in t.index:
        others = [fps[i] for i in np.where(ser != s_)[0]]
        mine = [fps[i] for i in np.where(ser == s_)[0]]
        prox[s_] = float(np.median([max(DataStructs.BulkTanimotoSimilarity(f_, others)) for f_ in mine])) if mine else float("nan")
    qm = [Chem.MolFromSmiles(s_) for s_ in QIAN]
    qf = [MG.GetFingerprint(m_) for m_ in qm]
    prox["QIAN2024"] = float(np.median([max(DataStructs.BulkTanimotoSimilarity(f_, fps)) for f_ in qf]))
    q = json.loads((R / "e223b_result.json").read_text())
    rows = []
    for s_ in t.index:
        rows.append(dict(series=s_, prox=prox[s_], logp=t.loc[s_, "LOGP"], s_ord=t.loc[s_, "S_ORD"], s_a=t.loc[s_, "S_A"]))
    rows.append(dict(series="QIAN2024", prox=prox["QIAN2024"], logp=q["LOGP"]["auc"], s_ord=q["S_ORD"]["auc"], s_a=q["S_A"]["auc"]))
    T = pd.DataFrame(rows)
    T["gain_ord"], T["gain_a"] = T["s_ord"] - T["logp"], T["s_a"] - T["logp"]
    T["n_ser"] = T["series"].map(size).fillna(0).astype(int)
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))
    T.to_csv(R / "e225_table.csv", index=False)
    P = T[T["series"] != "QIAN2024"].reset_index(drop=True)
    rng = np.random.default_rng(225)
    rho, p = spearmanr(P["prox"], P["gain_ord"])
    lo, hi = boot_rho(P["prox"], P["gain_ord"], rng, a.n_boot)
    reading = "SIMILARITY EXPLAINS THE GAIN" if (rho >= 0.50 and lo > 0) else ("REVERSED" if (rho <= -0.30 and hi < 0) else "NOT SHOWN")
    print(f"\nPRIMARY (11 series): Spearman(proximity, S_ORD - LOGP) = {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]  ->  {reading}")
    rA, _ = spearmanr(P["prox"], P["gain_a"])
    loA, hiA = boot_rho(P["prox"], P["gain_a"], rng, a.n_boot)
    rL, _ = spearmanr(P["prox"], P["logp"])
    loL, hiL = boot_rho(P["prox"], P["logp"], rng, a.n_boot)
    rS, _ = spearmanr(P["prox"], P["n_ser"])
    r12, _ = spearmanr(T["prox"], T["gain_ord"])
    med = P["prox"].median()
    hi_g, lo_g = P.loc[P["prox"] > med, "gain_ord"], P.loc[P["prox"] <= med, "gain_ord"]
    rank_q = int((T["prox"] > prox["QIAN2024"]).sum()) + 1
    print(f"secondary: rho(proximity, S_A - LOGP) {rA:+.3f} [{loA:+.3f}, {hiA:+.3f}]; rho(proximity, LOGP AUC) {rL:+.3f} [{loL:+.3f}, {hiL:+.3f}]; rho(proximity, series size) {rS:+.3f}")
    print(f"mean S_ORD - LOGP: above median proximity ({len(hi_g)} series) {hi_g.mean():+.3f}, at or below ({len(lo_g)}) {lo_g.mean():+.3f}; 12-series rho {r12:+.3f}")
    print(f"Qian: proximity {prox['QIAN2024']:.3f}, rank {rank_q} of {len(T)} (1 = closest); gain S_ORD {T.iloc[-1]['gain_ord']:+.3f}, S_A {T.iloc[-1]['gain_a']:+.3f}")
    (R / "e225_result.json").write_text(json.dumps(dict(reading=reading, rho=float(rho), lo=lo, hi=hi, rho_gain_a=float(rA), rho_logp=float(rL), rho_size=float(rS), rho_12=float(r12),
                                                        qian_rank=rank_q, qian_prox=prox["QIAN2024"]), indent=1))
    print("wrote reports\\e225_table.csv, e225_result.json")


if __name__ == "__main__":
    main()
