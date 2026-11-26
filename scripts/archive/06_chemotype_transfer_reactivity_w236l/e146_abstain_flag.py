#!/usr/bin/env python
"""
E146 (declared in docs/experiment_log.md BEFORE it is run): does a per-compound ABSTAIN flag built from BAG8/GF disagreement mark scores that are less reliable? Evaluation only; BAG8, GF and CONS are not changed.
Flag (fixed now, label-free): d = |z(BAG8) - z(GF)| with z computed over the 28,965-compound decoy pool as in E143; a compound is FLAGGED if d exceeds the 80th percentile of d in that pool. Same threshold for every set (no set-specific tuning). Controls: RAND (remove the same fraction of positives and of decoys at random, 100 repeats, matched to the flag's removal rates per set) and EXTR (flag by extremity max(|zB|,|zG|) above its pool 80th percentile, which tests that disagreement is not just 'unusual scores').
Sets as in E143 (E78 clean P vs R, structure-key clean, metric AUC; Icagen and every Angelini file, cluster-weighted AUC vs 50 property-matched decoys, flagged decoys removed from each positive's own list). Angelini DESCRIPTIVE ONLY as in E105. Metric: CONS = (z(BAG8)+z(GF))/2 (primary); BAG8 and GF descriptive. Metric on kept compounds only. Retention = fraction of POSITIVES kept.
Gates (>= 5 sets, else CANNOT BE RESOLVED): A1 mean over sets of CONS(kept by FLAG) - CONS(all) >= +0.02 with 95 % bootstrap-over-sets lower bound > 0 AND improvement in >= 4 sets; A2 mean FLAG - RAND >= +0.015 AND mean FLAG - EXTR >= 0; A3 mean positive retention >= 0.60 (an abstain flag that discards most positives is not usable). Readings: ABSTAIN FLAG SUPPORTED if A1, A2, A3; HELPS BUT COSTS COVERAGE if A1 and A2 but not A3; NOT SHOWN otherwise. Nothing is adopted from this run (development look on sets already seen; confirmatory set would be the E116 ChEMBL positives).
Predictions: A1 ~35 %; A2 ~25 %; A3 ~55 % (med-chem positives are far from the MLSMR pool, so many may disagree); SUPPORTED ~12 %, HELPS BUT COSTS COVERAGE ~15 %, NOT SHOWN ~70 %, CANNOT ~3 %.
Usage: python scripts\\e146_abstain_flag.py [--workers 8] [--per-pos 50] [--n-boot 5000] [--n-rand 100]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import roc_auc_score

SEED = 2026
KEYS = ("BAG8", "GF", "CONS")
Q = 80.0


def disagreement(zb, zg):
    return np.abs(np.asarray(zb, float) - np.asarray(zg, float))


def extremity(zb, zg):
    return np.maximum(np.abs(np.asarray(zb, float)), np.abs(np.asarray(zg, float)))


def gate_eval(rows, n_boot, seed=SEED):
    """rows: {set: dict(all=, flag=, rand=, extr=, ret=)}; returns gate values"""
    sets = list(rows)
    d1 = np.array([rows[s]["flag"] - rows[s]["all"] for s in sets])
    d2 = np.array([rows[s]["flag"] - rows[s]["rand"] for s in sets])
    d3 = np.array([rows[s]["flag"] - rows[s]["extr"] for s in sets])
    ret = np.array([rows[s]["ret"] for s in sets])
    rng = np.random.default_rng(seed)
    bs = [d1[rng.integers(0, len(sets), len(sets))].mean() for _ in range(n_boot)]
    lo = float(np.percentile(bs, 2.5))
    a1 = d1.mean() >= 0.02 and lo > 0 and int((d1 > 0).sum()) >= 4
    a2 = d2.mean() >= 0.015 and d3.mean() >= 0
    a3 = ret.mean() >= 0.60
    return dict(d1=float(d1.mean()), lo=lo, n_pos=int((d1 > 0).sum()), d2=float(d2.mean()), d3=float(d3.mean()), ret=float(ret.mean()), A1=bool(a1), A2=bool(a2), A3=bool(a3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-rand", type=int, default=100)
    a = ap.parse_args()
    from analog_ranking_suite import build_scorer
    from chembl_variant_eval import FILES, build_decoys, load_smiles
    from chem_utils import standardize
    from common import DIRS, ensure_directories
    from company_eval import butina, share
    from e133_overlap_audit import key14
    from gc_v2_decoys import props
    from gf_followup_eval import GF
    from icagen_eval import PASSED, col, cw_mean
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    scorer, _ = build_scorer(R, P_, a.workers, False)
    gf = GF(R, a.workers)
    sp = pd.read_csv(P_ / "hts_split.csv")
    pool = []
    for s in pd.read_csv(P_ / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm = props(pool)
    print(f"decoy pool {len(pool)}: scoring ...")
    S_pool, g_pool = scorer(pool), gf(pool)
    mu = {"BAG8": S_pool["BAG8"].mean(), "GF": np.nanmean(g_pool)}
    sd = {"BAG8": S_pool["BAG8"].std() + 1e-9, "GF": np.nanstd(g_pool) + 1e-9}

    def models(S, g):
        zb, zg = (S["BAG8"] - mu["BAG8"]) / sd["BAG8"], (g - mu["GF"]) / sd["GF"]
        return {"BAG8": np.asarray(S["BAG8"], float), "GF": np.asarray(g, float), "CONS": (zb + zg) / 2}

    M_pool = models(S_pool, g_pool)


    zf = lambda S, g: ((np.asarray(S["BAG8"], float) - mu["BAG8"]) / sd["BAG8"], (np.asarray(g, float) - mu["GF"]) / sd["GF"])
    zbp, zgp = zf(S_pool, g_pool)
    Td = float(np.percentile(disagreement(zbp, zgp), Q))
    Te = float(np.percentile(extremity(zbp, zgp), Q))
    print(f"flag thresholds from the pool ({Q:.0f}th percentile): disagreement {Td:.3f}, extremity {Te:.3f}")
    rng = np.random.default_rng(SEED)
    res = {}

    # ---------------- E78 clean P vs R (row-level AUC)
    devkeys = {k for k in (key14(s) for s in sp.loc[sp["split"] == "dev", "smiles_std"].dropna().unique()) if k}
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "R"])].reset_index(drop=True)
    s78 = s78[[key14(x) not in devkeys for x in s78["smi"]]].reset_index(drop=True)
    g78 = np.asarray(gf(list(s78["smi"])), float)
    zb, zg = zf({"BAG8": s78["BAG8"].to_numpy(float)}, g78)
    y = (s78["group"] == "P").to_numpy().astype(int)
    cons = (zb + zg) / 2
    def auc_k(v, keep):
        yk = y[keep]
        return float(roc_auc_score(yk, v[keep])) if 0 < yk.sum() < len(yk) else np.nan
    allk = np.ones(len(y), bool)
    kf = disagreement(zb, zg) <= Td
    ke = extremity(zb, zg) <= Te
    frac_all = kf.mean()
    rr = []
    for _ in range(a.n_rand):
        kk = np.zeros(len(y), bool)
        kk[rng.permutation(len(y))[: int(round(frac_all * len(y)))]] = True
        rr.append(auc_k(cons, kk))
    res["E78 (P vs R)"] = dict(all=auc_k(cons, allk), flag=auc_k(cons, kf), rand=float(np.nanmean(rr)), extr=auc_k(cons, ke), ret=float(kf[y == 1].mean()),
                              desc={"BAG8": (auc_k(zb, allk), auc_k(zb, kf)), "GF": (auc_k(zg, allk), auc_k(zg, kf))})

    # ---------------- med-chem sets
    def mc_set(name, pos):
        lab = butina(pos)[0]
        own, _ = build_decoys(pos, pool, pm, a.per_pos)
        S, g = scorer(pos), gf(pos)
        zbp_, zgp_ = zf(S, g)
        Zp = {"BAG8": zbp_, "GF": zgp_, "CONS": (zbp_ + zgp_) / 2}
        Zd = {"BAG8": zbp, "GF": zgp, "CONS": (zbp + zgp) / 2}
        n = len(pos)

        def metric(key, keep_pos, keep_pool):
            idx = np.flatnonzero(keep_pos)
            sh = []
            for i in idx:
                o = np.asarray(own[i])
                o = o[keep_pool[o]]
                sh.append(share(Zp[key][i], Zd[key][o]) if len(o) else np.nan)
            sh = np.array(sh, float)
            ok = ~np.isnan(sh)
            if not ok.any():
                return np.nan
            v = np.full(n, np.nan)
            v[idx[ok]] = sh[ok]
            return cw_mean(v, lab, idx[ok])

        all_p, all_d = np.ones(n, bool), np.ones(len(pool), bool)
        fp = disagreement(zbp_, zgp_) <= Td
        fd = disagreement(zbp, zgp) <= Td
        ep = extremity(zbp_, zgp_) <= Te
        ed = extremity(zbp, zgp) <= Te
        rr = []
        for _ in range(a.n_rand):
            kp = np.zeros(n, bool)
            kp[rng.permutation(n)[: max(1, int(round(fp.mean() * n)))]] = True
            kd = rng.random(len(pool)) < fd.mean()
            rr.append(metric("CONS", kp, kd))
        res[name] = dict(all=metric("CONS", all_p, all_d), flag=metric("CONS", fp, fd), rand=float(np.nanmean(rr)), extr=metric("CONS", ep, ed), ret=float(fp.mean()),
                         desc={k: (metric(k, all_p, all_d), metric(k, fp, fd)) for k in ("BAG8", "GF")})

    c_ = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src_, smi_ = col(c_, "source"), col(c_, "smiles", "bindingdb_smiles", "smiles_std")
    c_ = c_[c_[src_].isin(PASSED)]
    if "new_positive" in c_.columns:
        c_ = c_[c_["new_positive"].str.lower().isin(["true", "1", "yes"])]
    mc_set("Icagen", list(c_[c_[smi_].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi_].drop_duplicates()))
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        if len(lst) >= 5:
            mc_set(f"Angelini {n_} (descr.)", lst)

    print(f"\n{'set':24s} {'ALL':>6s} {'FLAG':>6s} {'RAND':>6s} {'EXTR':>6s} {'kept pos':>8s}   BAG8 all->flag   GF all->flag")
    for s, r in res.items():
        print(f"{s:24s} {r['all']:6.3f} {r['flag']:6.3f} {r['rand']:6.3f} {r['extr']:6.3f} {r['ret']:8.2f}   {r['desc']['BAG8'][0]:.3f}->{r['desc']['BAG8'][1]:.3f}   {r['desc']['GF'][0]:.3f}->{r['desc']['GF'][1]:.3f}")
    if len(res) < 5:
        reading = "CANNOT BE RESOLVED"
        print(f"CANNOT BE RESOLVED ({len(res)} sets < 5)")
        ev = {}
    else:
        ev = gate_eval(res, a.n_boot)
        print(f"A1 FLAG - ALL mean {ev['d1']:+.3f} (lower bound {ev['lo']:+.3f}; improved in {ev['n_pos']}/{len(res)} sets; needs >= +0.02, lb > 0, >= 4 sets): {ev['A1']}")
        print(f"A2 FLAG - RAND mean {ev['d2']:+.3f} (>= +0.015) and FLAG - EXTR mean {ev['d3']:+.3f} (>= 0): {ev['A2']}")
        print(f"A3 mean positive retention {ev['ret']:.2f} (>= 0.60): {ev['A3']}")
        reading = "ABSTAIN FLAG SUPPORTED" if (ev["A1"] and ev["A2"] and ev["A3"]) else "HELPS BUT COSTS COVERAGE" if (ev["A1"] and ev["A2"]) else "NOT SHOWN"
    print(f"\nREADING (as declared): {reading}")
    (R / "e146_result.json").write_text(json.dumps(dict(reading=reading, thresholds=dict(Td=Td, Te=Te), sets=res, gates=ev), default=float))


if __name__ == "__main__":
    main()
