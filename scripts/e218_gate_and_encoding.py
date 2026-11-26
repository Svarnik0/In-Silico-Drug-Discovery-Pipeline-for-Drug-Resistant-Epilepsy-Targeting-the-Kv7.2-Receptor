#!/usr/bin/env python
"""
E218 (declared in docs/experiment_log.md BEFORE it is run): IS THE LIPOPHILICITY EFFECT A GATE, WHERE DOES THE VENDOR SHORTLIST SIT RELATIVE TO IT, DO W AND C ALREADY ENCODE IT, AND WHAT DOES A GATE-AWARE SELECTION LOOK LIKE. Production models untouched; no gate of the project moves; nothing adopted as a model. Needs reports\\all_extractions_combined.csv, reports\\phase3_table_newC2.csv, reports\\e217_cro_selection.csv (optional, for the overlap), scripts\\e214_series_trained_biohaven.py. Data and cleaning as E216/E217 (11 evaluation series, Crippen logP). GATE = 4.0 (fixed here from the E217 band lift; no tuning), UB = 90th percentile of logP of the labelled evaluation-series A compounds (5.45 in E217; recomputed).
PART A, WHERE THE SHORTLIST SITS (descriptive). logP quantiles (10/25/50/75/90 %) and the share with logP >= GATE for: labelled A, labelled I (evaluation series), the vendor top 200 by rank_best, the eligible (n_flags == 0) vendor top 200, the vendor top 500, the whole vendor table. Reading (declared): MOSTLY BELOW THE GATE if the share >= GATE among the eligible top 200 is < 0.5 x the share among labelled A; otherwise IN THE LABELLED RANGE.
PART B, DO W AND C ENCODE LOGP. Spearman correlation of logP with pctW, pctC and -rank_best over the WHOLE vendor table, and WITHIN CLUSTERS (Butina 0.40 on the top 200, clusters >= 3 members; logP and each score centred on the cluster mean, then pooled Spearman). Reading (declared): ENCODED if the whole-table |rho| >= 0.30 for pctW or pctC; WITHIN-CLUSTER ENCODED if the pooled centred |rho| >= 0.20 for either; otherwise NOT ENCODED (at that level).
PART C, GATE VERSUS LINEAR (nested leave-one-series-out over the 11 evaluation series, AUC A vs I inside the series, equal-weight mean, series bootstrap 5,000). Scores: LIN = logP; STEP = 1[logP >= t]; STEP_LIN = 1[logP >= t] + 0.01 x logP; t chosen from {3.0, 3.5, 4.0, 4.5, 5.0} by the mean AUC on the other series. Also within chemotype clusters of the labelled series (Butina 0.40) the pooled concordance of 1[logP >= GATE] (ties 0.5), as in E217 Part D. Reading (declared): GATE BETTER if nested STEP_LIN >= LIN + 0.02; EQUAL if within +/- 0.02; GATE WORSE if <= LIN - 0.02.
PART D, GATE-AWARE SELECTION (fixed here, applied once). Universe top 200 by rank_best, Butina 0.40 clusters, eligible = n_flags == 0. A cluster is GATED if it has an eligible member with GATE <= logP <= UB. Gated clusters are ordered by the best rank_best of those members and come first; ungated clusters follow ordered by their best eligible rank_best. K = 40 clusters. Pick: the eligible member with GATE <= logP <= UB and the best rank_best (logP does not rank above the gate, E217 A2); for ungated clusters the E217 stage-2 pick (highest logP <= UB among eligible members; else the best rank_best eligible member). Written: reports\\e218_cro_selection.csv. Reported: number of gated clusters in the universe, number of the 40 selected that are gated, logP median/90th percentile of the picks, mean herg_p, pgp_p and n_flags (and herg/pgp flag counts) of the picks against the E217 picks and against the baseline (best rank_best eligible member), overlap of the picks with the E217 picks, and the same count of gated clusters in the top 500 universe (descriptive sensitivity, no selection written).
Predictions (mine, blind): A: MOSTLY BELOW THE GATE (80 %; labelled A share >= 4 is 0.81 from E217, I share 0.40); B: whole-table ENCODED (45 %), within-cluster NOT ENCODED (60 %); C: EQUAL (60 %), GATE BETTER (15 %), GATE WORSE (25 %); the step concordance within clusters 0.60-0.68; D: fewer than 40 gated clusters among the top 200 (55 %); overlap with the E217 picks at least 50 % (50 %); mean herg_p of the E218 picks higher than that of the E217 picks (65 %).
Caveats: the labels compare actives with the authors' inactives (often polar), so a gate near logP 4 may only separate these; the vendor flag models are partly validated (E27-E29); the gate is a property of the labelled series, not a statement about Kv7.2 binding; Part D is a procedure whose only evidence is E217 Part D and this run's Part C; the prospective CRO result is the proof.
Refuses to run twice (reports\\e218_result.json) without --force-rescore.
Usage: python scripts\\e218_gate_and_encoding.py
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr

from chem_utils import standardize
from common import DIRS, ensure_directories
from e214_series_trained_biohaven import auc2, butina_sim

RDLogger.DisableLog("rdApp.*")
ORD = {"I": 0, "G": 1, "A": 2}
MERGE = {"AMATO2011_T1": "AMATO2011", "AMATO2011_T2": "AMATO2011", "AMATO2011_T3": "AMATO2011", "ML213_2011_T1": "ML213_2011", "ML213_2011_T2": "ML213_2011", "BIOHAVEN_WO2023164538": "BIOHAVEN_WO2023164536"}
GATE = 4.0
TS = [3.0, 3.5, 4.0, 4.5, 5.0]
K_CLUSTERS = 40
QS = [10, 25, 50, 75, 90]


def boot_mean(v, rng, n):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def conc(x, lab, cl):
    num = den = 0.0
    for c_ in np.unique(cl):
        ix = cl == c_
        a_ = x[ix & (lab == "A")]
        i_ = x[ix & (lab == "I")]
        if len(a_) and len(i_):
            d_ = a_[:, None] - i_[None, :]
            num += float(((d_ > 0).sum() + 0.5 * (d_ == 0).sum()))
            den += len(a_) * len(i_)
    return (num / den if den else float("nan")), den


def qrow(x):
    x = np.asarray(x, float)
    return {f"q{q}": float(np.percentile(x, q)) for q in QS} | {"n": int(len(x)), "share_ge_gate": float((x >= GATE).mean())}


def pr(name, d):
    print(f"  {name:28s} n {d['n']:5d}  logP q10/25/50/75/90 " + "/".join(f"{d[f'q{q}']:.2f}" for q in QS) + f"  share >= {GATE}: {d['share_ge_gate']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    if (R / "e218_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e218_result.json exists: E218 already ran (--force-rescore needs a logged reason)")
    raw = pd.read_csv(R / "all_extractions_combined.csv", dtype=str, keep_default_na=False)
    raw = raw[raw["label"].isin(ORD) & (raw["source"] != "KNOPP_US9481653")]
    raw["series"] = raw["source"].map(lambda s_: MERGE.get(s_, s_))
    recs = []
    for sr, lb, s_ in zip(raw["series"], raw["label"], raw["smiles"]):
        m_ = standardize(s_)
        if m_ is not None:
            recs.append((sr, lb, Chem.MolToSmiles(m_), MolToInchiKey(m_)[:14]))
    d = pd.DataFrame(recs, columns=["series", "label", "smiles", "key"])
    size = d.groupby("series").size()
    owner = d.assign(sz=d["series"].map(size)).sort_values("sz", ascending=False).drop_duplicates("key").set_index("key")["series"]
    d = d[d["series"] == d["key"].map(owner)]
    lab_sets = d.groupby(["series", "key"])["label"].agg(lambda x: set(x))
    conf = {(s_, k_) for (s_, k_), v_ in lab_sets.items() if len(v_) > 1}
    d = d[[(s_, k_) not in conf for s_, k_ in zip(d["series"], d["key"])]].drop_duplicates(["series", "key"]).reset_index(drop=True)
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    for c_ in "AGI":
        if c_ not in cnt.columns:
            cnt[c_] = 0
    elig = [s_ for s_ in cnt.index if cnt.loc[s_, "A"] >= 5 and cnt.loc[s_, "I"] >= 5]
    lab = d["label"].to_numpy()
    ser = d["series"].to_numpy()
    mols = [Chem.MolFromSmiles(s_) for s_ in d["smiles"]]
    logp = np.array([Crippen.MolLogP(m_) for m_ in mols])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m_) for m_ in mols]
    ev = np.isin(ser, elig)
    ub = float(np.percentile(logp[ev & (lab == "A")], 90))
    rng = np.random.default_rng(218)
    out = dict(eligible=elig, UB=ub, GATE=GATE)
    print(f"labelled compounds {len(d)}; evaluation series {len(elig)}; GATE {GATE}; UB {ub:.2f}", flush=True)

    # vendor table
    vt0 = pd.read_csv(R / "phase3_table_newC2.csv").sort_values("rank_best").reset_index(drop=True)
    vs, keep = [], []
    for i_, s_ in enumerate(vt0["smiles"]):
        m_ = standardize(s_) if isinstance(s_, str) else None
        if m_ is not None:
            vs.append(Chem.MolToSmiles(m_))
            keep.append(i_)
    vt0 = vt0.iloc[keep].reset_index(drop=True)
    vt0["smi_std"] = vs
    vt0["logP"] = [Crippen.MolLogP(Chem.MolFromSmiles(s_)) for s_ in vs]
    nf = pd.to_numeric(vt0["n_flags"], errors="coerce").fillna(99) if "n_flags" in vt0.columns else pd.Series(0, index=vt0.index)
    vt0["eligible"] = nf == 0
    top200 = vt0.head(200).reset_index(drop=True)

    # ---------------- Part A ----------------
    print("\nPART A: where the vendor shortlist sits (logP quantiles and share >= GATE)")
    A = {}
    A["labelled_A"] = qrow(logp[ev & (lab == "A")])
    A["labelled_I"] = qrow(logp[ev & (lab == "I")])
    A["vendor_top200"] = qrow(top200["logP"])
    A["vendor_top200_eligible"] = qrow(top200.loc[top200["eligible"], "logP"])
    A["vendor_top500"] = qrow(vt0.head(500)["logP"])
    A["vendor_all"] = qrow(vt0["logP"])
    for k_, v_ in A.items():
        pr(k_, v_)
    rdA = "MOSTLY BELOW THE GATE" if A["vendor_top200_eligible"]["share_ge_gate"] < 0.5 * A["labelled_A"]["share_ge_gate"] else "IN THE LABELLED RANGE"
    print("READING A (as declared): " + rdA)
    out["A"] = A
    out["reading_A"] = rdA

    # ---------------- Part B ----------------
    print("\nPART B: do W and C encode logP?")
    B = {}
    cols = {"pctW": vt0.get("pctW"), "pctC": vt0.get("pctC"), "neg_rank_best": -vt0["rank_best"]}
    for nm, col in cols.items():
        if col is None:
            print(f"  {nm}: column not in the table")
            continue
        B[nm] = dict(whole=float(spearmanr(vt0["logP"], col, nan_policy="omit")[0]))
    vf = [gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in top200["smi_std"]]
    top200["cluster"] = butina_sim(vf, 0.40)
    csz = top200["cluster"].map(top200["cluster"].value_counts())
    big = top200[csz >= 3].copy()
    for nm in list(B):
        src = {"pctW": "pctW", "pctC": "pctC", "neg_rank_best": "rank_best"}[nm]
        sgn = -1.0 if nm == "neg_rank_best" else 1.0
        if len(big) >= 6:
            x = big["logP"] - big.groupby("cluster")["logP"].transform("mean")
            y = sgn * big[src] - (sgn * big[src]).groupby(big["cluster"]).transform("mean")
            B[nm]["within_cluster"] = float(spearmanr(x, y, nan_policy="omit")[0])
        else:
            B[nm]["within_cluster"] = float("nan")
        print(f"  {nm:14s} whole-table Spearman {B[nm]['whole']:+.3f}   within-cluster (centred, {len(big)} compounds in clusters >= 3) {B[nm]['within_cluster']:+.3f}")
    whole = any(abs(B[k_]["whole"]) >= 0.30 for k_ in ("pctW", "pctC") if k_ in B)
    within = any(abs(B[k_]["within_cluster"]) >= 0.20 for k_ in ("pctW", "pctC") if k_ in B and np.isfinite(B[k_]["within_cluster"]))
    rdB = f"whole table {'ENCODED' if whole else 'NOT ENCODED'}; within clusters {'ENCODED' if within else 'NOT ENCODED'}"
    print("READING B (as declared): " + rdB)
    out["B"] = B
    out["reading_B"] = rdB

    # ---------------- Part C ----------------
    print("\nPART C: gate versus linear (nested leave-one-series-out)")

    def sc(kind, t, x):
        if kind == "LIN":
            return x
        if kind == "STEP":
            return (x >= t).astype(float)
        return (x >= t).astype(float) + 0.01 * x

    tabs = {}
    for kind, ts in (("LIN", [0]), ("STEP", TS), ("STEP_LIN", TS)):
        for t in ts:
            tabs[(kind, t)] = {s_: auc2(sc(kind, t, logp[ser == s_]), lab[ser == s_], ["A"], ["I"]) for s_ in elig}
    res = {}
    for kind, ts in (("LIN", [0]), ("STEP", TS), ("STEP_LIN", TS)):
        v, ch = [], {}
        for hs in elig:
            oth = [s_ for s_ in elig if s_ != hs]
            bt = max(ts, key=lambda t: np.nanmean([tabs[(kind, t)][s_] for s_ in oth]))
            ch[hs] = bt
            v.append(tabs[(kind, bt)][hs])
        m_, l_, h_ = boot_mean(v, rng, a.n_boot)
        res[kind] = dict(mean=m_, lo=l_, hi=h_, chosen=ch)
        print(f"  {kind:8s} nested mean AUC {m_:.3f} [{l_:.3f}, {h_:.3f}]; thresholds chosen: {sorted(set(ch.values()))}")
    diff = res["STEP_LIN"]["mean"] - res["LIN"]["mean"]
    rdC = "GATE BETTER" if diff >= 0.02 else ("GATE WORSE" if diff <= -0.02 else "EQUAL")
    print(f"READING C (as declared): STEP_LIN - LIN = {diff:+.3f} -> {rdC}")
    cv = []
    for s_ in elig:
        ix = np.where(ser == s_)[0]
        cl = butina_sim([fps[i] for i in ix], 0.40)
        c1, w1 = conc((logp[ix] >= GATE).astype(float), lab[ix], cl)
        if w1 > 0:
            cv.append(c1)
    m_, l_, h_ = boot_mean(cv, rng, a.n_boot)
    print(f"  within-cluster concordance of 1[logP >= {GATE}]: {m_:.3f} [{l_:.3f}, {h_:.3f}] over {len(cv)} series")
    out["C"] = dict(res=res, diff=diff, reading=rdC, step_concordance=dict(mean=m_, lo=l_, hi=h_, n=len(cv)))

    # ---------------- Part D ----------------
    print("\nPART D: gate-aware selection")

    def cluster_table(top):
        vff = [gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in top["smi_std"]]
        t = top.copy()
        t["cluster"] = butina_sim(vff, 0.40)
        return t

    def n_gated(t):
        g = t[t["eligible"] & (t["logP"] >= GATE) & (t["logP"] <= ub)]
        return int(g["cluster"].nunique())

    rows = []
    for c_, g in top200.groupby("cluster"):
        ge = g[g["eligible"]]
        if ge.empty:
            continue
        base = ge.sort_values("rank_best").iloc[0]
        gz = ge[(ge["logP"] >= GATE) & (ge["logP"] <= ub)]
        inw = ge[ge["logP"] <= ub]
        e217 = inw.sort_values(["logP", "rank_best"], ascending=[False, True]).iloc[0] if len(inw) else base
        if len(gz):
            pick, gated = gz.sort_values("rank_best").iloc[0], True
        else:
            pick, gated = e217, False
        rows.append(dict(cluster=int(c_), size=int(len(g)), gated=gated, order_key=float(pick["rank_best"]) if gated else float(base["rank_best"]),
                         pick=pick, base=base, e217=e217))
    rows.sort(key=lambda r_: (not r_["gated"], r_["order_key"]))
    sel_rows, ref = [], []
    for r_ in rows[:K_CLUSTERS]:
        p_, b_, e_ = r_["pick"], r_["base"], r_["e217"]
        ref.append((p_, b_, e_))
        sel_rows.append(dict(cluster=r_["cluster"], size=r_["size"], gated=r_["gated"], pick_smiles=p_["smi_std"], pick_rank_best=float(p_["rank_best"]), pick_logP=float(p_["logP"]),
                             pick_n_flags=p_.get("n_flags", np.nan), pick_herg_p=p_.get("herg_p", np.nan), pick_pgp_p=p_.get("pgp_p", np.nan),
                             baseline_smiles=b_["smi_std"], e217_smiles=e_["smi_std"], differs_from_baseline=bool(p_["smi_std"] != b_["smi_std"])))
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(R / "e218_cro_selection.csv", index=False)
    ng200 = sum(1 for r_ in rows if r_["gated"])
    top500 = cluster_table(vt0.head(500).reset_index(drop=True))
    ng500 = n_gated(top500)
    print(f"  clusters with an eligible member in the top 200: {len(rows)}; gated clusters {ng200}; selected {len(sel)} of which gated {int(sel['gated'].sum())}; gated clusters in the top 500 universe (sensitivity): {ng500}")

    def summ(sub, nm):
        pk = pd.DataFrame([x_.to_dict() for x_ in sub])
        o = dict(median_logP=float(pk["logP"].median()), q90_logP=float(pk["logP"].quantile(0.9)))
        for c_ in ("herg_p", "pgp_p", "n_flags"):
            if c_ in pk.columns:
                o["mean_" + c_] = float(pd.to_numeric(pk[c_], errors="coerce").mean())
        for c_ in ("herg_flag", "pgp_both"):
            if c_ in pk.columns:
                o["sum_" + c_] = float(pd.to_numeric(pk[c_].astype(str).map({"True": 1, "False": 0}.get), errors="coerce").fillna(pd.to_numeric(pk[c_], errors="coerce")).sum())
        print(f"  {nm:10s} " + "  ".join(f"{k_} {v_:.2f}" for k_, v_ in o.items()))
        return o

    D = dict(gated_top200=ng200, gated_top500=ng500, selected=len(sel), selected_gated=int(sel["gated"].sum()))
    D["picks"] = summ([r_[0] for r_ in ref], "E218 picks")
    D["e217"] = summ([r_[2] for r_ in ref], "E217 rule")
    D["baseline"] = summ([r_[1] for r_ in ref], "baseline")
    f217 = R / "e217_cro_selection.csv"
    if f217.exists():
        e17 = set(pd.read_csv(f217)["pick_smiles"])
        ov = int(sum(1 for s_ in sel["pick_smiles"] if s_ in e17))
        print(f"  overlap of the E218 picks with the written E217 picks: {ov} of {len(sel)}")
        D["overlap_e217_file"] = ov
    print("  wrote reports\\e218_cro_selection.csv")
    out["D"] = D
    (R / "e218_result.json").write_text(json.dumps(out, indent=1, default=str))
    print("wrote reports\\e218_result.json")


if __name__ == "__main__":
    main()
