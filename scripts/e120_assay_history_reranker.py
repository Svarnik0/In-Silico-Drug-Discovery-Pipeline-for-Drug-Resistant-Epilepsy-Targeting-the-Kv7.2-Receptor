#!/usr/bin/env python
"""
E120 (declared in docs/experiment_log.md BEFORE it is run): is a compound's PubChem assay history (how often it is active in OTHER assays) a usable signal for separating confirmed Kv7.2 openers (P) from parental-cell artefacts (H_art), and does it add to BAG8?
Data: reports/e78_scores.csv (non-dev compounds of the E78 groups with BAG8, C2, B0, NN scores). Groups P, H_art, H_unc, R. R is subsampled (300, seed 2026) to limit PubChem requests.
Per compound (PubChem assay summary, E117 cache and fetcher): active fraction f_all = active / (active + inactive) over all AIDs EXCEPT the Kv7 screen family {2239, 2287, 2282, 2283, 2558}, one outcome per AID, >= 30 tested AIDs to be kept.
f_noflux: the same excluding assays whose name matches flux|thallium|potassium|KCNQ|Kv\\d|Kir|hERG|ion channel|potentiator|membrane potential.
Score 'looks like a real opener' = -f. Nothing is trained: the signal is a single number per compound.
Usage: python scripts\\e120_assay_history_reranker.py [--n-boot 2000] [--n-r 300] [--no-net]
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score

from common import DIRS, ensure_directories
from company_eval import butina
from e117_promiscuity import fetch
from e118_reactive_flag import frac

RDLogger.DisableLog("rdApp.*")
FLUX = re.compile(r"flux|thallium|potassium|KCNQ|Kv\d|Kir|hERG|ion channel|potentiator|membrane potential", re.I)
SEED = 2026


def auc(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return roc_auc_score(y, np.r_[pos, neg])


def cluster_boot(df, score_col, g1, g2, lab, n, rng):
    """cluster bootstrap 95 % interval of AUC(g1 vs g2) for one score column"""
    ids = np.unique(lab[df.index.to_numpy()])
    byc = {c: np.where(lab[df.index.to_numpy()] == c)[0] for c in ids}
    grp, sc = df["group"].to_numpy(), df[score_col].to_numpy()
    out = []
    for _ in range(n):
        pick = np.concatenate([byc[c] for c in rng.choice(ids, size=len(ids))])
        a, b = sc[pick][grp[pick] == g1], sc[pick][grp[pick] == g2]
        if len(a) and len(b):
            out.append(auc(a, b))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-r", type=int, default=300)
    ap.add_argument("--pause", type=float, default=0.3)
    ap.add_argument("--no-net", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    rng = np.random.default_rng(SEED)
    sc = pd.read_csv(R / "e78_scores.csv")
    print("E78 evaluation set:", sc["group"].value_counts().to_dict())
    r_all = sc[sc["group"] == "R"]
    r_pick = r_all.sample(n=min(a.n_r, len(r_all)), random_state=SEED)
    d = pd.concat([sc[sc["group"].isin(["P", "H_art", "H_unc"])], r_pick]).reset_index(drop=True)
    cf = R / "e117_assaysummary_cache.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}
    for i, cid in enumerate(d["cid"]):
        fetch(int(cid), cache, a.pause, not a.no_net)
        if i % 25 == 0:
            cf.write_text(json.dumps(cache))
            print(f"  fetched {i}/{len(d)}", flush=True)
    cf.write_text(json.dumps(cache))
    f_all = [frac(cache, int(c), lambda nm: True) for c in d["cid"]]
    f_nf = [frac(cache, int(c), lambda nm: not FLUX.search(nm or "")) for c in d["cid"]]
    d["f_all"], d["n_all"] = [x[0] for x in f_all], [x[1] for x in f_all]
    d["f_nf"], d["n_nf"] = [x[0] for x in f_nf], [x[1] for x in f_nf]
    n0 = len(d)
    d = d[(d["n_all"] >= 30) & (d["n_nf"] >= 30)].reset_index(drop=True)
    print(f"kept {len(d)} of {n0} compounds with >= 30 tested AIDs (all and non-flux): " + str(d["group"].value_counts().to_dict()))
    d.to_csv(R / "e120_assay_history.csv", index=False)
    # clusters for the bootstrap
    ok = [Chem.MolFromSmiles(s) is not None for s in d["smiles"]]
    d = d[ok].reset_index(drop=True)
    lab, _ = butina(list(d["smiles"]), 0.5)
    print(f"Butina 0.50 clusters over the evaluated compounds: {len(np.unique(lab))}")
    z = lambda v: (v - v.mean()) / v.std()
    d["s_hist"] = -d["f_all"]
    d["s_noflux"] = -d["f_nf"]
    d["zB"], d["zH"] = z(d["BAG8"]), z(d["s_hist"])
    d["s_comb"] = d["zB"] + d["zH"]
    print("\n== median active fraction per group (f_all / f_noflux)")
    for g in ("P", "H_art", "H_unc", "R"):
        x = d[d["group"] == g]
        if len(x):
            print(f"  {g:6s} n={len(x):4d}  f_all median {x['f_all'].median():.4f}  f_noflux median {x['f_nf'].median():.4f}")
    res = {}
    P, H, Rr = (d[d["group"] == g] for g in ("P", "H_art", "R"))
    if len(P) < 30 or len(H) < 30:
        print("fewer than 30 P or H_art kept: descriptive only, no verdict")
        return
    print("\n== AUC P vs H_art (higher = P ranked above artefacts)")
    for nm, col in (("BAG8", "BAG8"), ("assay history -f_all", "s_hist"), ("assay history -f_noflux", "s_noflux"), ("BAG8 + history (z-sum)", "s_comb")):
        res[nm] = auc(P[col], H[col])
        ci = cluster_boot(d[d["group"].isin(["P", "H_art"])], col, "P", "H_art", lab, a.n_boot, rng)
        res[nm + "_ci"] = ci
        print(f"  {nm:26s} {res[nm]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
    print("== AUC P vs R (hit-likeness; must not collapse)")
    for nm, col in (("BAG8", "BAG8"), ("assay history -f_all", "s_hist"), ("BAG8 + history (z-sum)", "s_comb")):
        res["PR_" + nm] = auc(P[col], Rr[col])
        print(f"  {nm:26s} {res['PR_' + nm]:.3f}")
    print(f"descriptive: H_art vs R by f_all (artefacts hit more assays?) AUC {auc(H['f_all'], Rr['f_all']):.3f}; P vs H_unc by -f_all {auc(P['s_hist'], d[d['group'] == 'H_unc']['s_hist']) if (d['group'] == 'H_unc').any() else float('nan'):.3f}")
    a1 = res["assay history -f_all"] >= 0.70 and res["assay history -f_all_ci"][0] > 0.60
    a2 = res["BAG8 + history (z-sum)"] >= res["BAG8"] + 0.05 and res["PR_BAG8 + history (z-sum)"] >= res["PR_BAG8"] - 0.03
    a3 = res["assay history -f_noflux"] >= 0.60
    print(f"\nA1 history alone >= 0.70 with lower bound > 0.60: {'MET' if a1 else 'NOT MET'}")
    print(f"A2 combined >= BAG8 + 0.05 on P vs H_art AND P vs R >= BAG8 - 0.03: {'MET' if a2 else 'NOT MET'}")
    print(f"A3 not an echo of other flux assays (non-flux history >= 0.60): {'MET' if a3 else 'NOT MET'}")
    ph = d[d["group"].isin(["P", "H_art"])]
    top = ph[ph["BAG8"] >= ph["BAG8"].median()]
    if (top["group"] == "P").sum() >= 10 and (top["group"] == "H_art").sum() >= 10:
        print(f"descriptive, post-filter use: among P and H_art with BAG8 at or above their median (P {int((top['group'] == 'P').sum())}, H_art {int((top['group'] == 'H_art').sum())}): AUC of -f_all {auc(top[top['group'] == 'P']['s_hist'], top[top['group'] == 'H_art']['s_hist']):.3f}")
    reading = ("USABLE as an assay-history re-ranker for compounds that have PubChem history (screening-library triage only)" if a1 and a2 and a3
               else "ECHO of other flux assays: the signal exists but disappears without flux-type assays" if a1 and a2
               else "SIGNAL EXISTS but fails the hit-likeness guard (random inactives are quiet by construction): at most a post-filter among already-ranked hits; needs its own declared test" if a1 and a3
               else "NOT SHOWN")
    print("READING (as declared): " + reading)
    (R / "e120_result.json").write_text(json.dumps({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in res.items()} | {"A1": bool(a1), "A2": bool(a2), "A3": bool(a3), "reading": reading}, default=float, indent=1))


if __name__ == "__main__":
    main()
