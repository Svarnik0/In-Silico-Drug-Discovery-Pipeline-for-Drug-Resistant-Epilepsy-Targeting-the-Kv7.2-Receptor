#!/usr/bin/env python
"""
E182 (declared in docs/experiment_log.md BEFORE it is run): band-as-ranking (E181 arms) restricted to the HARD families, so that W is not at the ceiling.
No refits: reads reports\\e181_fold_rows.csv (written by the user's E181 run; columns family, label, pctW, pctGF, maxsim, top5, band).
HARD families (fixed now by the rule 'W cw-AUC < 0.95 in the original E179 layer B', numbers from the log): Knopp, paper_OSTACOLO2020_JMC63_163, chembl_g0, chembl_g2, chembl_g6, chembl_small, paper_BOCK2019_CMC14_952, chembl_g7, chembl_g3, Icagen, chembl_g4. (Secondary, descriptive: the four families named by the user: Knopp, Ostacolo, chembl_g0, Icagen.)
Arms exactly as in E181 (A_W, A1 shrink 1.0/0.8/0.4, A2 band-calibrated LR, A3a route OUT to GF, A3b route OUT to mean(W, GF), A4 similarity-feature LR). A2 and A4 are fitted leave-family-out on the rows of ALL other families in the file (19 families), and evaluated on the held-out hard family. Evaluation list = rows of the hard families only (positives + their 1,000 decoys each).
Gate (same as E181, fixed now): an arm HELPS if precision@100 minus W >= +0.05 with 99 % family-bootstrap (2,000) lower bound > 0 AND the number of hard families with a positive in the top 200 falls by at most 2. Reported: p@50/100/200, AUC, EF1 %, families in top 200; AUC difference to W with the same bootstrap (DESCRIPTIVE, not a gate).
Predictions: NO GAIN ~65 %; A3a or A3b raise AUC by >= +0.02 (descriptive) ~55 %; A2 or A4 help p@100 ~15 %; A1 ~3 %; W p@100 below 0.95 on this list ~60 %.
Limits: the 11 families were chosen because W scored lowest, which biases the list toward cases where W has room (and toward regression to the mean for any arm); decoys are library-style; the rows come from E181 with the four Angelini files as separate families (old definition), so calibrators were trained with sibling-supported rows; 11 families give wide intervals.
Usage: python scripts\\e182_hard_families_band.py   (no GPU/CPU load; seconds)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HARD = ["Knopp", "paper_OSTACOLO2020_JMC63_163", "chembl_g0", "chembl_g2", "chembl_g6", "chembl_small",
        "paper_BOCK2019_CMC14_952", "chembl_g7", "chembl_g3", "Icagen", "chembl_g4"]
USER4 = ["Knopp", "paper_OSTACOLO2020_JMC63_163", "chembl_g0", "Icagen"]
R = next(p for p in Path(__file__).resolve().parents if (p / "scripts" / "common.py").exists()) / "reports"
SEED = 2026


def main():
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "e181_fold_rows.csv"
    D = pd.read_csv(p)
    D["band"] = np.where(D["maxsim"] >= 0.50, "IN", np.where(D["maxsim"] >= 0.35, "BORDER", "OUT"))
    allf = sorted(D["family"].unique())
    miss = [f for f in HARD if f not in allf]
    if miss:
        sys.exit(f"hard families not in the rows file: {miss}")
    lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))
    D["lw"] = lg(D["pctW"].clip(0.001, 0.999))
    wb = D["band"].map({"IN": 1.0, "BORDER": 0.8, "OUT": 0.4})
    D["A_W"] = D["pctW"]
    D["A1"] = wb * D["pctW"] + (1 - wb) * 0.5
    D["A3a"] = np.where(D["band"] == "OUT", D["pctGF"], D["pctW"])
    D["A3b"] = np.where(D["band"] == "OUT", 0.5 * D["pctW"] + 0.5 * D["pctGF"], D["pctW"])
    D["bB"] = (D["band"] == "BORDER").astype(float)
    D["bO"] = (D["band"] == "OUT").astype(float)
    X2 = np.c_[D["lw"], D["bB"], D["bO"], D["lw"] * D["bB"], D["lw"] * D["bO"]]
    X4 = np.c_[D["lw"], D["maxsim"], D["lw"] * D["maxsim"], D["top5"]]
    D["A2"] = np.nan
    D["A4"] = np.nan
    for f in HARD:
        te = (D["family"] == f).to_numpy()
        for nm, XX in (("A2", X2), ("A4", X4)):
            m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(XX[~te], D.loc[~te, "label"])
            D.loc[te, nm] = m.decision_function(XX[te])
    ARMS = ["A_W", "A1", "A2", "A3a", "A3b", "A4"]
    rng = np.random.default_rng(SEED)

    def run(fams, tag):
        S = D[D["family"].isin(fams)].reset_index(drop=True)
        lab = S["label"].to_numpy()
        fam = S["family"].to_numpy()

        def met(idx, arm):
            sc = S[arm].to_numpy()[idx]
            lb = lab[idx]
            o = np.argsort(-sc, kind="stable")
            out = {f"p{k}": float(lb[o[:k]].mean()) for k in (50, 100, 200)}
            out["auc"] = float(roc_auc_score(lb, sc)) if 0 < lb.sum() < len(lb) else np.nan
            k1 = max(1, int(0.01 * len(lb)))
            out["ef1"] = float(lb[o[:k1]].mean() / max(lb.mean(), 1e-9))
            top = o[:200]
            out["fam200"] = len(set(fam[idx][top][lb[top] == 1]))
            return out

        allidx = np.arange(len(S))
        M = {a: met(allidx, a) for a in ARMS}
        print(f"\n=== {tag}: {len(fams)} families, {int(lab.sum())} positives, {int((1 - lab).sum())} decoys ===")
        print(f"{'arm':6s} {'p@50':>6s} {'p@100':>6s} {'p@200':>6s} {'AUC':>6s} {'EF1%':>6s} {'fam200':>7s}")
        for a in ARMS:
            m = M[a]
            print(f"{a:6s} {m['p50']:6.3f} {m['p100']:6.3f} {m['p200']:6.3f} {m['auc']:6.3f} {m['ef1']:6.2f} {m['fam200']:7d}")
        fidx = {f: np.where(fam == f)[0] for f in fams}
        dp = {a: [] for a in ARMS[1:]}
        da = {a: [] for a in ARMS[1:]}
        for _ in range(2000):
            pick = rng.choice(len(fams), len(fams))
            ii = np.concatenate([fidx[fams[j]] for j in pick])
            mw = met(ii, "A_W")
            for a in ARMS[1:]:
                ma = met(ii, a)
                dp[a].append(ma["p100"] - mw["p100"])
                da[a].append(ma["auc"] - mw["auc"])
        helps = []
        print("p@100 minus W [99% bootstrap] | AUC minus W [99%, descriptive] | families in top 200 vs W")
        for a in ARMS[1:]:
            d0 = M[a]["p100"] - M["A_W"]["p100"]
            lo, hi = np.percentile(dp[a], [0.5, 99.5])
            a0 = M[a]["auc"] - M["A_W"]["auc"]
            alo, ahi = np.nanpercentile(da[a], [0.5, 99.5])
            guard = M[a]["fam200"] >= M["A_W"]["fam200"] - 2
            ok = d0 >= 0.05 and lo > 0 and guard
            print(f"  {a:4s} {d0:+.3f} [{lo:+.3f}, {hi:+.3f}] | {a0:+.3f} [{alo:+.3f}, {ahi:+.3f}] | {M[a]['fam200']} vs {M['A_W']['fam200']} guard {'ok' if guard else 'FAIL'} {'HELPS' if ok else ''}")
            if ok:
                helps.append(a)
        return helps

    h = run(HARD, "PRIMARY: 11 hard families (W < 0.95 in E179 layer B)")
    print(f"READING (as declared): {'BAND RANKING HELPS (' + ', '.join(h) + ')' if h else 'NO GAIN'}")
    run(USER4, "SECONDARY (descriptive): the four families named by the user")
    print("\nper-family W AUC in this file (for reference):")
    for f in HARD:
        q = D[D["family"] == f]
        print(f"  {f:32s} {roc_auc_score(q['label'], q['pctW']):.3f}")


if __name__ == "__main__":
    main()
