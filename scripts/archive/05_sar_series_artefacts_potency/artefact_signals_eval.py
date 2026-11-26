#!/usr/bin/env python
"""
E90: four routes to recognise parental-cell artefacts (H_art) against confirmed clean openers (P) among the compounds retested in AID 2287/2282. Declared in docs/experiment_log.md BEFORE it is run.
  Stage 1  PubChem assay-history features per compound (PUG REST assaysummary; needs internet; cached in reports/e90_assay_history/)
  Stage 2  bit scan: Morgan r1/r2 substructure bits, Fisher + BH-FDR, cluster-representative check, in-fold bit model
  Stage 3  measured-response profile from the downloaded AID 2239 / 2287 / 2282 tables (not applicable to virtual compounds)
  Stage 4  scaffold-level artefact rates with hierarchical shrinkage (seen-scaffold and novel-scaffold tests)
Input: reports/e78_pubchem_groups.csv (cid, group, smiles); AID tables in data/external/pubchem. No model is trained on the dev HTS here, so dev compounds are kept.
Usage: python scripts/artefact_signals_eval.py [--n-boot 3000] [--skip-fetch] [--no-network-features]
"""
from __future__ import annotations

import argparse
import io
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from artefact_rules_eval import SEED, auc, bh, butina_labels, cl_boot, feats
from chem_utils import standardize
from common import DIRS, ensure_directories
from pubchem_kcnq2_fetch import find_file, outcome

RDLogger.DisableLog("rdApp.*")
GATE_AUC = 0.612          # E84a properties-only AUC (0.562) + 0.05, fixed in the log before the run
EXCL_AIDS = {2239, 2287, 2282, 2283, 2558}
KCN_RX = re.compile(r"kcnq|kv7|kv ?7\.|voltage-gated channel subfamily q", re.I)
TL_RX = re.compile(r"thalli|\btl\+|tl flux|fluxor|flux", re.I)
CELL_RX = re.compile(r"\bcho\b|cho-k1|\bhek|hek-?293|parental|untransfected", re.I)
CH_RX = re.compile(r"channel|\bkir|\bkv\d|herg|\bnav\d|\bcav\d|\btrp|kcn|\bkca|\bhcn|\bk2p|\btask|\bgirk|\bbk\b", re.I)


# ------------------------------------------------------------------ stage 1: assay history
def _col(df, *keys):
    for c in df.columns:
        if all(k in c.lower() for k in keys):
            return c
    return None


def _parse(txt):
    df = pd.read_csv(io.StringIO(txt), low_memory=False)
    return df


def _get(cids, tries=3):
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{','.join(map(str, cids))}/assaysummary/CSV"
    for t in range(tries):
        try:
            r = requests.get(url, timeout=300)
        except requests.RequestException as e:
            print("   request error", e)
            time.sleep(3 * (t + 1))
            continue
        if r.status_code == 200:
            return r.text
        if r.status_code == 404:
            return ""                      # PubChem: no assay data for these CIDs
        if r.status_code in (429, 503):
            time.sleep(5 * (t + 1))
            continue
        print("   PubChem HTTP", r.status_code, r.text[:150])
        return None
    return None


def fetch_history(cids, cache, batch=20, pause=0.4):
    cache.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cids if not (cache / f"{c}.csv").exists()]
    print(f"[1] assay history: {len(cids)} compounds, {len(cids) - len(todo)} cached, {len(todo)} to fetch")
    failed = 0
    for i in range(0, len(todo), batch):
        b = todo[i:i + batch]
        txt = _get(b)
        if txt is None:                     # retry one by one
            for c in b:
                t1 = _get([c])
                if t1 is None:
                    failed += 1
                    continue
                (cache / f"{c}.csv").write_text(t1)
                time.sleep(pause)
            continue
        if txt.strip():
            df = _parse(txt)
            cc = _col(df, "cid")
            for c in b:
                sub = df[pd.to_numeric(df[cc], errors="coerce") == c] if cc else df.iloc[0:0]
                sub.to_csv(cache / f"{c}.csv", index=False)
        else:
            for c in b:
                (cache / f"{c}.csv").write_text("")
        time.sleep(pause)
        if (i // batch) % 10 == 0:
            print(f"   {min(i + batch, len(todo))}/{len(todo)}")
    if failed:
        print(f"   WARNING: {failed} compounds could not be fetched (treated as missing history)")
    return failed


def history_features(cids, cache):
    rows = []
    n_excl = 0
    for c in cids:
        f = cache / f"{c}.csv"
        d = pd.read_csv(f, low_memory=False) if f.exists() and f.stat().st_size > 5 else pd.DataFrame()
        fetched = f.exists()
        base = dict(cid=c, fetched=int(fetched), n_assays=0, n_active=0, tl_n=0, tl_act=0, cell_n=0, cell_act=0, ch_n=0, ch_act=0)
        if len(d):
            ca, co, cn, ct, cty = _col(d, "aid"), _col(d, "outcome"), _col(d, "assay", "name"), _col(d, "target", "name") or _col(d, "target", "gi"), _col(d, "assay", "type")
            aid = pd.to_numeric(d[ca], errors="coerce")
            name = d[cn].fillna("").astype(str) if cn else pd.Series("", index=d.index)
            tgt = d[ct].fillna("").astype(str) if ct else pd.Series("", index=d.index)
            out = d[co].fillna("").astype(str).str.lower()
            drop = aid.isin(EXCL_AIDS) | name.str.contains(KCN_RX) | tgt.str.contains(KCN_RX)
            if cty:
                drop |= d[cty].fillna("").astype(str).str.lower().eq("summary")
            n_excl += int(drop.sum())
            d, name, out = d[~drop], name[~drop], out[~drop]
            keep = out.isin(["active", "inactive"])
            d, name, out = d[keep], name[keep], out[keep]
            act = out.eq("active")
            base["n_assays"], base["n_active"] = int(len(d)), int(act.sum())
            for k, rx in (("tl", TL_RX), ("cell", CELL_RX), ("ch", CH_RX)):
                m = name.str.contains(rx)
                base[f"{k}_n"], base[f"{k}_act"] = int(m.sum()), int((m & act).sum())
        rows.append(base)
    H = pd.DataFrame(rows)
    H["has_history"] = (H["n_assays"] > 0).astype(int)
    H["active_frac"] = np.where(H["n_assays"] > 0, H["n_active"] / H["n_assays"].clip(lower=1), 0.0)
    H["tl_act_frac"] = np.where(H["tl_n"] > 0, H["tl_act"] / H["tl_n"].clip(lower=1), 0.0)
    H["promiscuous"] = ((H["n_assays"] >= 20) & (H["active_frac"] >= 0.10)).astype(int)
    print(f"[1] excluded {n_excl} assay rows (the five KCNQ2-project AIDs, any KCNQ/Kv7 assay, summary AIDs)")
    return H


HIST_FEATS = ["has_history", "log_n_assays", "active_frac", "log_n_active", "log_tl_n", "tl_act_frac", "log_cell_act", "log_ch_act"]


def hist_matrix(H):
    X = pd.DataFrame({"has_history": H["has_history"], "log_n_assays": np.log1p(H["n_assays"]), "active_frac": H["active_frac"], "log_n_active": np.log1p(H["n_active"]),
                      "log_tl_n": np.log1p(H["tl_n"]), "tl_act_frac": H["tl_act_frac"], "log_cell_act": np.log1p(H["cell_act"]), "log_ch_act": np.log1p(H["ch_act"])})
    return X[HIST_FEATS]


# ------------------------------------------------------------------ shared CV
def folds_for(lab, r, k=5):
    perm = np.random.default_rng(SEED + r).permutation(np.unique(lab))
    gmap = {c: i % k for i, c in enumerate(perm)}
    return np.array([gmap[c] for c in lab])


def cv_logit(X, y, lab, reps=5, C=0.3, grouped=True):
    X = np.asarray(X, float)
    oof = np.zeros(len(y))
    for r in range(reps):
        fold = folds_for(lab, r) if grouped else np.random.default_rng(SEED + r).integers(0, 5, len(y))
        for k in range(5):
            tr, te = fold != k, fold == k
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=C).fit(sc.transform(X[tr]), y[tr])
            oof[te] += clf.decision_function(sc.transform(X[te])) / reps
    return oof


def report(name, y, s, lab, n_boot, rng):
    a = auc(y, s)
    lo, hi = cl_boot(y, s, lab, n_boot, rng)
    ok = a >= GATE_AUC and lo > 0.5
    print(f"   {name:46s} AUC {a:.3f} [{lo:.3f}, {hi:.3f}]  {'MEETS GATE' if ok else ''}")
    return a, lo, hi, ok


# ------------------------------------------------------------------ stage 2: bit scan
def bit_table(mols):
    gen = G.GetMorganGenerator(radius=2)
    return [set(gen.GetSparseCountFingerprint(m).GetNonzeroElements().keys()) for m in mols]    # environments of radius 0-2


def bit_matrix(bits, min_support, lab):
    cnt = defaultdict(list)
    for i, s in enumerate(bits):
        for b in s:
            cnt[b].append(i)
    keep = [b for b, ix in cnt.items() if len(ix) >= min_support and len(set(lab[ix])) >= 5]
    M = np.zeros((len(bits), len(keep)), bool)
    for j, b in enumerate(keep):
        M[cnt[b], j] = True
    return M, keep


def fisher_cols(M, y):
    ps = np.ones(M.shape[1])
    na, nb = int(y.sum()), int((1 - y).sum())
    for j in range(M.shape[1]):
        a = int((M[:, j] & (y == 1)).sum())
        b = int((M[:, j] & (y == 0)).sum())
        ps[j] = fisher_exact([[a, na - a], [b, nb - b]])[1]
    return ps


# ------------------------------------------------------------------ stage 4: scaffold priors
def scaffolds(mols):
    s1, s2 = [], []
    for m in mols:
        try:
            sc = MurckoScaffold.GetScaffoldForMol(m)
            smi = Chem.MolToSmiles(sc)
            gen = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc)) if smi else ""
        except Exception:
            smi, gen = "", ""
        s1.append(smi or "NOSCAF")
        s2.append(gen or "NOSCAF")
    return np.array(s1), np.array(s2)


def shrunk_scores(tr_idx, te_idx, y, s1, s2, k=4.0):
    p0 = float(y[tr_idx].mean())
    def rates(keys):
        d = defaultdict(lambda: [0, 0])
        for i in tr_idx:
            d[keys[i]][0] += int(y[i])
            d[keys[i]][1] += 1
        return d
    d2, d1 = rates(s2), rates(s1)
    out = np.zeros(len(te_idx))
    for n, i in enumerate(te_idx):
        a2, n2 = d2.get(s2[i], [0, 0]) if s2[i] in d2 else (0, 0)
        r2 = (a2 + k * p0) / (n2 + k)
        a1, n1 = d1.get(s1[i], [0, 0]) if s1[i] in d1 else (0, 0)
        out[n] = (a1 + k * r2) / (n1 + k)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=3000)
    ap.add_argument("--skip-fetch", action="store_true", help="use the cache only")
    ap.add_argument("--no-network-features", action="store_true", help="skip stage 1")
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    g = pd.read_csv(R / "e78_pubchem_groups.csv")
    g = g[g["group"].isin(["P", "H_art"])].copy()
    g["m"] = [standardize(s) for s in g["smiles"]]
    g = g[[m is not None for m in g["m"]]].copy()
    g["smi"] = [Chem.MolToSmiles(m) for m in g["m"]]
    g = g.drop_duplicates(["group", "smi"]).reset_index(drop=True)
    y = (g["group"] == "H_art").astype(int).to_numpy()
    mols = list(g["m"])
    lab = butina_labels(mols)
    rng = np.random.default_rng(SEED)
    print(f"P {int((1 - y).sum())}, H_art {int(y.sum())}, Butina-0.50 clusters {len(np.unique(lab))}; gate AUC >= {GATE_AUC} with cluster-bootstrap lower bound > 0.5")
    F = pd.DataFrame([feats(m) for m in mols])
    oof_prop = cv_logit(F.to_numpy(float), y, lab)
    print("\n== Reference: properties-only logistic (13 descriptors), cluster-grouped CV (E84a: 0.562)")
    A0 = report("properties-only (in this run)", y, oof_prop, lab, a.n_boot, rng)
    res = {}

    # ---- stage 1
    print("\n== Stage 1: PubChem assay-history features (the five KCNQ2-project AIDs and any KCNQ/Kv7 assay are excluded)")
    if not a.no_network_features:
        cids = sorted(set(g["cid"].astype(int)))
        if not a.skip_fetch:
            fetch_history(cids, R / "e90_assay_history")
        H = history_features(g["cid"].astype(int).tolist(), R / "e90_assay_history")
        H.assign(group=g["group"].values, id=g["cid"].values).to_csv(R / "e90_assay_history_features.csv", index=False)
        cov = float(H["has_history"].mean())
        print(f"   fetched {int(H['fetched'].sum())}/{len(H)}; compounds with >= 1 usable other-assay result: {100 * cov:.0f} % (P {100 * H.loc[y == 0, 'has_history'].mean():.0f} %, H_art {100 * H.loc[y == 1, 'has_history'].mean():.0f} %)")
        X = hist_matrix(H)
        print("   univariate (direction-free AUC, medians artefact vs clean):")
        pv = []
        for c in HIST_FEATS:
            v = X[c].to_numpy(float)
            aa = auc(y, v)
            pv.append(mannwhitneyu(v[y == 1], v[y == 0]).pvalue)
            print(f"      {c:14s} AUC {max(aa, 1 - aa):.3f} ({'higher' if aa > 0.5 else 'lower'} in artefacts)  med {np.median(v[y == 1]):.2f} vs {np.median(v[y == 0]):.2f}")
        qv = bh(pv)
        print("      BH-FDR:", {c: round(float(q), 3) for c, q in zip(HIST_FEATS, qv)})
        print("   models, cluster-grouped CV:")
        o_n = cv_logit(np.log1p(H[["n_assays"]]).to_numpy(float), y, lab)
        report("control: n_assays only (compound age/ubiquity)", y, o_n, lab, a.n_boot, rng)
        o_h = cv_logit(X.to_numpy(float), y, lab)
        res["G1"] = report("history features only (8)", y, o_h, lab, a.n_boot, rng)
        o_hp = cv_logit(np.hstack([X.to_numpy(float), F.to_numpy(float)]), y, lab)
        res["G1b"] = report("history + properties", y, o_hp, lab, a.n_boot, rng)
        inc = auc(y, o_hp) - A0[0]
        print(f"   increment of history over properties-only: {inc:+.3f}")
        res["cov"] = cov
        res["inc"] = inc
        print(f"   promiscuous (>= 20 assays, >= 10 % active) share: artefacts {100 * H.loc[y == 1, 'promiscuous'].mean():.1f} %, clean {100 * H.loc[y == 0, 'promiscuous'].mean():.1f} %")
    else:
        print("   skipped")

    # ---- stage 2
    print("\n== Stage 2: Morgan-environment bit scan (radius <= 2, support >= 10 compounds in >= 5 clusters)")
    bits = bit_table(mols)
    M, keep = bit_matrix(bits, 10, lab)
    print(f"   {len(keep)} bits tested")
    p_all = fisher_cols(M, y)
    q_all = bh(p_all)
    cl_ids = np.unique(lab)
    pmed = []
    reps_ps = []
    for r in range(20):
        rr = np.random.default_rng(SEED + 100 + r)
        sel = np.array([rr.choice(np.where(lab == c)[0]) for c in cl_ids])
        reps_ps.append(fisher_cols(M[sel], y[sel]))
    pmed = np.median(np.array(reps_ps), axis=0)
    hit = (q_all < 0.10) & (pmed < 0.05)
    print(f"   compound-level FDR < 0.10: {int((q_all < 0.10).sum())}; also median cluster-representative p < 0.05: {int(hit.sum())}; smallest FDR {q_all.min():.3f}")
    order = np.argsort(p_all)[:10]
    tb = pd.DataFrame({"bit": np.array(keep)[order], "n_compounds": M[:, order].sum(0), "n_artefact": [int((M[:, j] & (y == 1)).sum()) for j in order], "p": p_all[order], "FDR": q_all[order], "p_cluster_rep": pmed[order]})
    print(tb.to_string(index=False))
    tb.to_csv(R / "e90_bit_scan_top.csv", index=False)
    # in-fold bit model
    oof_b = np.zeros(len(y))
    for r in range(3):
        fold = folds_for(lab, r)
        for k in range(5):
            tr, te = fold != k, fold == k
            top = np.argsort(fisher_cols(M[tr], y[tr]))[:20]
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.3).fit(M[tr][:, top].astype(float), y[tr])
            oof_b[te] += clf.decision_function(M[te][:, top].astype(float)) / 3
    res["G2"] = report("in-fold top-20 bits logistic", y, oof_b, lab, a.n_boot, rng)
    res["G2hit"] = int(hit.sum())

    # ---- stage 3
    print("\n== Stage 3: measured-response profile (descriptive; only for compounds that were measured)")
    prof = {}
    cidv = g["cid"].astype(int).to_numpy()
    for aid in (2239, 2287, 2282):
        f = find_file(aid, ext)
        if f is None:
            print(f"   AID {aid}: file not found, skipped")
            continue
        d = pd.read_csv(f, low_memory=False)
        cc = [c for c in d.columns if c.upper() == "PUBCHEM_CID"][0]
        d["cid"] = pd.to_numeric(d[cc], errors="coerce")
        d = d.dropna(subset=["cid"])
        d["cid"] = d["cid"].astype(int)
        num = [c for c in d.columns if c not in (cc, "cid") and not re.search(r"(^|_)(SID|CID|RESULT_TAG|EXT_DATASOURCE|SMILES)", c.upper())]
        d[num] = d[num].apply(pd.to_numeric, errors="coerce")
        num = [c for c in num if d[c].notna().sum() > 50 and d[c].nunique() > 3]
        agg = d.groupby("cid")[num].mean()
        for c in num:
            prof[f"{aid}:{c}"] = pd.Series(cidv).map(agg[c]).to_numpy(float)
        print(f"   AID {aid}: numeric columns used: {num}")
    prows = []
    for k, v in prof.items():
        ok = ~np.isnan(v)
        if (ok & (y == 1)).sum() < 20 or (ok & (y == 0)).sum() < 20:
            continue
        aa = auc(y[ok], v[ok])
        p = mannwhitneyu(v[ok & (y == 1)], v[ok & (y == 0)]).pvalue
        prows.append((k, int(ok.sum()), max(aa, 1 - aa), "higher" if aa > 0.5 else "lower", p, np.median(v[ok & (y == 1)]), np.median(v[ok & (y == 0)])))
    if prows:
        pt = pd.DataFrame(prows, columns=["column", "n", "AUC", "dir_in_artefacts", "p", "median_art", "median_clean"])
        pt["FDR"] = bh(pt["p"].to_numpy())
        pt = pt.sort_values("AUC", ascending=False)
        pt.to_csv(R / "e90_response_profile.csv", index=False)
        print(pt.head(15).to_string(index=False))
        cand = pt[~pt["column"].str.startswith("2282:")]
        if len(cand):
            top = cand.iloc[0]
            v = prof[top["column"]]
            ok = ~np.isnan(v)
            lo, hi = cl_boot(y[ok], v[ok] * (1 if top["dir_in_artefacts"] == "higher" else -1), lab[ok], a.n_boot, rng)
            res["G4"] = (float(top["AUC"]), float(lo), float(top["FDR"]), top["column"])
            print(f"   best non-parental column {top['column']}: AUC {top['AUC']:.3f} [{lo:.3f}, {hi:.3f}] FDR {top['FDR']:.3f}")
        print("   (2282 columns are circular: H_art is defined as active in 2282, so they are shown for description only)")
    else:
        print("   no usable numeric columns")

    # ---- stage 4
    print("\n== Stage 4: scaffold-level artefact rates, hierarchical shrinkage (Murcko -> generic Murcko -> global, k = 4)")
    s1, s2 = scaffolds(mols)
    for name, grouped in (("novel-scaffold test (cluster-grouped CV)", True), ("seen-scaffold test (random 5-fold)", False)):
        oof = np.zeros(len(y))
        reps = 5
        for r in range(reps):
            fold = folds_for(lab, r) if grouped else np.random.default_rng(SEED + r).integers(0, 5, len(y))
            for k in range(5):
                tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
                oof[te] += shrunk_scores(tr, te, y, s1, s2) / reps
        o = report(name, y, oof, lab, a.n_boot, rng)
        res["G3" if grouped else "G3_seen"] = o
    allr = []
    for sc in np.unique(s1):
        ix = np.where(s1 == sc)[0]
        if len(ix) >= 5:
            allr.append((sc, len(ix), int(y[ix].sum()), (y[ix].sum() + 4 * y.mean()) / (len(ix) + 4)))
    T = pd.DataFrame(allr, columns=["scaffold", "n", "n_artefact", "shrunk_rate"]).sort_values("shrunk_rate", ascending=False)
    T.to_csv(R / "e90_scaffold_rates.csv", index=False)
    print(f"   scaffolds with >= 5 compounds: {len(T)}; top five by shrunk artefact rate (global rate {y.mean():.2f}):")
    print(T.head(5).to_string(index=False))
    pyr = Chem.MolFromSmarts("O=C([NX3])c1nc([#6,#7,#8,#16])ncc1")
    sp = np.array([m.HasSubstructMatch(pyr) for m in mols])
    print(f"   2-substituted pyrimidine-4-carboxamides (the E80 series core, any 2-substituent): {int(sp.sum())} compounds, {int(y[sp].sum())} artefacts")

    # ---- readings
    print("\n== PRE-DECLARED READINGS (E90), descriptive; nothing adopted ==")
    if "G1" in res:
        cov_ok = res["cov"] >= 0.70
        r1 = cov_ok and res["G1"][3]
        r1b = cov_ok and res["G1b"][3] and res["inc"] >= 0.05
        print(f"   G1 history features alone meet the gate with coverage >= 70 % (coverage {100 * res['cov']:.0f} %): {r1}")
        print(f"   G1b history + properties meet the gate and add >= 0.05 over properties-only: {r1b}")
    print(f"   G2 bit scan: a bit with FDR < 0.10 and cluster-representative p < 0.05 [{res['G2hit']} found], or the in-fold bit model meets the gate: {res['G2hit'] > 0 or res['G2'][3]}")
    if "G4" in res:
        g4 = res["G4"]
        print(f"   G4 a measured non-parental column separates (AUC >= 0.65, bootstrap lower > 0.55, FDR < 0.05) [{g4[3]}]: {g4[0] >= 0.65 and g4[1] > 0.55 and g4[2] < 0.05}")
    print(f"   G3 scaffold prior meets the gate on novel scaffolds: {res['G3'][3]}   (seen-scaffold AUC {res['G3_seen'][0]:.3f}, reported only)")
    F.assign(group=g["group"], cid=g["cid"], oof_properties=oof_prop).to_csv(R / "e90_scores.csv", index=False)


if __name__ == "__main__":
    main()
