#!/usr/bin/env python
"""
E102: four different routes on the artefact problem in one script (parts 1-4). Declared in docs/experiment_log.md BEFORE it is run.
  Part 1  target fishing: do the P / H_art compounds differ in the ChEMBL targets of their close analogs (Tanimoto >= 0.70), overall and in two pre-declared families (ion channels, transporters/ATPases)?   [network: ChEMBL REST, cached]
  Part 2  similarity to electrophysiology-confirmed KCNQ2 openers (ChEMBL EC50 values from patch-clamp-type assays, not in the screen): does P resemble them more than H_art does?             [network: ChEMBL assay metadata, cached]
  Part 3  annotated shortlist: the 461 never-retested actives with BAG8 rank, alerts (E89 list incl. PAINS), nearest labelled analog (P / H_art), series flag, review category. No gate; AID 2282 status is 'not tested'.
  Part 4  selectivity-style ranking: BAG8 minus an artefact model trained on the DEV retested hits, evaluated on the non-dev retested hits (P vs H_art AUC increment, top-50 purity).
Light on the CPU (no HTS model is trained; one small logistic in part 4), so it can run next to a long job. Network parts are I/O bound.
Usage: python scripts/artefact_alternatives_eval.py [--parts 1,2,3,4] [--probe] [--n-boot 3000] [--pause 0.25]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from analog_ranking_suite import counts_fp, load_chembl
from artefact_rules_eval import SEED, bh, butina_labels
from chem_utils import standardize
from common import DIRS, ensure_directories
from screen_series_eval_e89 import alerts

RDLogger.DisableLog("rdApp.*")
MG = G.GetMorganGenerator(radius=2, fpSize=2048)
API = "https://www.ebi.ac.uk/chembl/api/data"
CUTOFF, MIN_PCHEMBL, MIN_LINKED = 70, 6.0, 8
COV_GATE, FDR_GATE, AUC_GATE, INC_GATE, DROP_GATE = 0.50, 0.05, 0.60, 0.03, 0.10
FAMILIES = {"ion channel": re.compile(r"channel", re.I), "transporter/ATPase": re.compile(r"transporter|exchanger|ATPase|pump|cotransporter|symporter|antiporter|carrier", re.I)}
EXCLUDE_TARGET = re.compile(r"KCNQ|Kv7|KQT|voltage-gated.*subfamily Q", re.I)
EPHYS = re.compile(r"patch|electrophys|voltage[- ]clamp|whole[- ]cell|current|oocyte|ionworks|patchxpress|qpatch|port-a-patch", re.I)
FLUX = re.compile(r"thallium|Tl\+|\bflux\b|rubidium|\bRb\b|fluorescen|FLIPR|membrane potential|dye", re.I)
SULFONYLPYRIMIDINE = Chem.MolFromSmarts("[#6]S(=O)(=O)c1ncccn1")


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def cl_auc_boot(y, s, lab, n, rng):
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    out = []
    for _ in range(n):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        if 0 < y[ix].sum() < len(ix):
            out.append(roc_auc_score(y[ix], s[ix]))
    return np.percentile(out, [2.5, 97.5])


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() or 1.0)


def share_top(art, score, k):
    k = int(max(1, min(k, len(art))))
    return float(art[np.argsort(-score, kind="stable")[:k]].mean())


# ------------------------------------------------------------------ ChEMBL access (cached)
class Chembl:
    def __init__(self, cache, pause):
        self.cache, self.pause, self.s = cache, pause, requests.Session()
        cache.mkdir(parents=True, exist_ok=True)

    def get(self, url, need=None):
        f = self.cache / (hashlib.md5(url.encode()).hexdigest() + ".json")
        if f.exists():
            return json.loads(f.read_text())
        last = None
        for attempt in range(4):
            try:
                r = self.s.get(url, timeout=120, headers={"Accept": "application/json"})
                if r.status_code in (400, 404):
                    return {"_error": f"HTTP {r.status_code}"}
                r.raise_for_status()
                js = r.json()
                if need and need not in js:
                    return {"_error": f"reply has no '{need}' key; keys {list(js)[:6]}; start {str(js)[:200]}"}
                f.write_text(json.dumps(js))
                time.sleep(self.pause)
                return js
            except (requests.RequestException, ValueError) as e:
                last = e
                time.sleep(2 ** attempt)
        return {"_error": str(last)}

    def neighbours(self, smi):
        js = {"_error": "no variant tried"}
        for safe in ("=", ""):   # as in the ChEMBL documentation example (brackets and parentheses percent-encoded, = left as is), then fully encoded
            js = self.get(f"{API}/similarity/{urllib.parse.quote(smi, safe=safe)}/{CUTOFF}.json?limit=50", need="molecules")
            if "_error" not in js:
                break
        out = []
        for m in js.get("molecules", []) or []:
            try:
                if float(m.get("similarity", 0)) < 99.999:
                    out.append(m["molecule_chembl_id"])
            except (TypeError, ValueError, KeyError):
                pass
        return out, js.get("_error")

    def target_activities(self, ids):
        if not ids:
            return []
        q = urllib.parse.urlencode({"molecule_chembl_id__in": ",".join(ids), "pchembl_value__gte": MIN_PCHEMBL, "limit": 1000})
        js = self.get(f"{API}/activity.json?{q}")
        return js.get("activities", []) or []


def target_keep(a):
    name = a.get("target_pref_name") or ""
    org = a.get("target_organism") or ""
    return bool(a.get("target_chembl_id")) and not EXCLUDE_TARGET.search(name) and "cricetulus" not in org.lower()


# ------------------------------------------------------------------ pool
def load_pool(R):
    g = pd.read_csv(R / "e78_pubchem_groups.csv")
    g = g[g["group"].isin(["P", "H_art"])].copy()
    g["m"] = [standardize(s) for s in g["smiles"]]
    g = g[[m is not None for m in g["m"]]].copy()
    g["smi"] = [Chem.MolToSmiles(m) for m in g["m"]]
    g = g.drop_duplicates(["group", "smi"]).reset_index(drop=True)
    g["cid"] = g["cid"].astype(int)
    y = (g["group"] == "H_art").astype(int).to_numpy()
    lab = butina_labels(list(g["m"]))
    return g, y, lab


# ------------------------------------------------------------------ part 1
def enrichment(L, y, lab, names, n_boot, rng):
    """L: compounds x features (bool); returns a table with Fisher p, BH q and a cluster-bootstrap interval of the difference in linked fraction (H_art minus P)"""
    L = np.asarray(L, bool)
    rows = []
    for j, nm in enumerate(names):
        a1, a0 = int((L[y == 1, j]).sum()), int((L[y == 0, j]).sum())
        tab = [[a1, int((y == 1).sum()) - a1], [a0, int((y == 0).sum()) - a0]]
        p = fisher_exact(tab)[1]
        rows.append({"feature": nm, "linked": a1 + a0, "H_art_frac": a1 / max((y == 1).sum(), 1), "P_frac": a0 / max((y == 0).sum(), 1), "p": p})
    t = pd.DataFrame(rows)
    if len(t) == 0:
        return t
    t["q"] = bh(t["p"].to_numpy())
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    diffs = []
    Lf = L.astype(float)
    for _ in range(n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        yy = y[ix]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        diffs.append(Lf[ix][yy == 1].mean(0) - Lf[ix][yy == 0].mean(0))
    d = np.array(diffs)
    t["diff"] = t["H_art_frac"] - t["P_frac"]
    t["lo"], t["hi"] = np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)
    return t


def part1(g, y, lab, R, a, rng):
    print("\n================ PART 1: target fishing (ChEMBL analogs, Tanimoto >= 0.70, pChEMBL >= 6) ================")
    ch = Chembl(R / "e102_chembl_cache", a.pause)
    if a.probe:
        smi = g["smi"].iloc[0]
        ids, err = ch.neighbours(smi)
        print(f"probe: {smi}\n  neighbours (self excluded): {len(ids)} {ids[:5]} error {err}")
        for safe in ("=", "", "()=#[]@+-"):
            raw_url = f"{API}/similarity/{urllib.parse.quote(smi, safe=safe)}/{CUTOFF}.json?limit=50"
            try:
                rr = requests.get(raw_url, timeout=120, headers={"Accept": "application/json"})
                body = rr.text[:200].replace("\n", " ")
                nm = len(rr.json().get("molecules", [])) if rr.status_code == 200 else "n/a"
            except Exception as e:
                rr, body, nm = None, str(e)[:200], "n/a"
            print(f"  variant safe={safe!r}: {raw_url}\n    HTTP {getattr(rr, 'status_code', 'none')}; molecules in the reply: {nm}; start of the reply: {body}")
        acts = ch.target_activities(ids[:10])
        print(f"  activities with pChEMBL >= {MIN_PCHEMBL}: {len(acts)}")
        for x in acts[:5]:
            print("   ", {k: x.get(k) for k in ("molecule_chembl_id", "target_chembl_id", "target_pref_name", "target_organism", "pchembl_value")})
        return None
    link, errs, nn_cov = [], 0, []
    for i, smi in enumerate(g["smi"]):
        ids, err = ch.neighbours(smi)
        errs += int(bool(err))
        acts = [x for x in ch.target_activities(ids) if target_keep(x)]
        link.append({(x["target_chembl_id"], x.get("target_pref_name") or x["target_chembl_id"]) for x in acts})
        nn_cov.append(len(ids))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(g)}; compounds with >= 1 linked target so far {sum(1 for s in link if s)}")
    has = np.array([len(s) > 0 for s in link])
    cov, cp, ca = has.mean(), has[y == 0].mean(), has[y == 1].mean()
    print(f"request errors {errs}; compounds with >= 1 ChEMBL analog {int(np.mean(np.array(nn_cov) > 0) * len(g))}; with >= 1 linked target: {100 * cov:.0f} % (P {100 * cp:.0f} %, H_art {100 * ca:.0f} %)")
    cnt = {}
    for s in link:
        for tid, nm in s:
            cnt[(tid, nm)] = cnt.get((tid, nm), 0) + 1
    tg = [k for k, v in cnt.items() if v >= MIN_LINKED]
    L = np.array([[k in s for k in tg] for s in link], bool) if tg else np.zeros((len(g), 0), bool)
    names = [f"{nm} [{tid}]" for tid, nm in tg]
    fam = np.array([[any(rx.search(nm) for _, nm in s) for rx in FAMILIES.values()] for s in link], bool)
    tf = enrichment(fam, y, lab, list(FAMILIES), a.n_boot, rng)
    tt = enrichment(L, y, lab, names, a.n_boot, rng) if len(tg) else pd.DataFrame()
    print(f"\n== families (2 tests): fraction of compounds with an analog hitting a target of the family, H_art vs P")
    for _, r in tf.iterrows():
        print(f"   {r['feature']:20s} linked {int(r['linked']):4d}  H_art {100 * r['H_art_frac']:.1f} %  P {100 * r['P_frac']:.1f} %  diff {100 * r['diff']:+.1f} pp [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]  p {r['p']:.3g}  q {r['q']:.3g}")
    print(f"\n== individual targets with >= {MIN_LINKED} linked compounds: {len(tg)} tested (BH over all)")
    if len(tt):
        for _, r in tt.sort_values("p").head(12).iterrows():
            print(f"   {r['feature'][:60]:60s} n {int(r['linked']):3d}  H_art {100 * r['H_art_frac']:.1f} %  P {100 * r['P_frac']:.1f} %  diff {100 * r['diff']:+.1f} pp [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]  q {r['q']:.3g}")
        tt.to_csv(R / "e102_target_enrichment.csv", index=False)
    hit_f = tf[(tf["q"] < FDR_GATE) & (tf["diff"] > 0) & (tf["lo"] > 0)]
    hit_t = tt[(tt["q"] < FDR_GATE) & (tt["diff"] > 0) & (tt["lo"] > 0)] if len(tt) else tt
    g_cov = cov >= COV_GATE and cp >= COV_GATE and ca >= COV_GATE
    print(f"\n   GATE part 1: coverage >= {COV_GATE:.0%} overall and per class: {g_cov}; a family or a target enriched in H_art with q < {FDR_GATE}, diff > 0 and bootstrap lower bound > 0: {len(hit_f) + len(hit_t) > 0} (families {len(hit_f)}, targets {len(hit_t)})  ->  {g_cov and len(hit_f) + len(hit_t) > 0}")
    return {"has": has}


# ------------------------------------------------------------------ part 2
def part2(g, y, lab, R, a, rng):
    print("\n================ PART 2: similarity to electrophysiology-confirmed KCNQ2 openers ================")
    d = load_chembl(R)
    ids = sorted(d["assay_chembl_id"].unique())
    ch = Chembl(R / "e102_chembl_cache", a.pause)
    meta = {}
    for k in range(0, len(ids), 40):
        js = ch.get(f"{API}/assay.json?{urllib.parse.urlencode({'assay_chembl_id__in': ','.join(ids[k:k + 40]), 'limit': 1000})}")
        for x in js.get("assays", []) or []:
            meta[x["assay_chembl_id"]] = (x.get("description") or x.get("assay_description") or "")
    print(f"assays in the ChEMBL cache {len(ids)}; descriptions retrieved {len(meta)}")
    if len(meta) < 0.5 * len(ids):
        print("   too few descriptions retrieved: stop part 2 (no verdict)")
        return None
    d["desc"] = d["assay_chembl_id"].map(meta).fillna("")
    d["ephys"] = [bool(EPHYS.search(s)) and not FLUX.search(s) for s in d["desc"]]
    d["flux"] = [bool(FLUX.search(s)) for s in d["desc"]]
    pool_ik = set(Chem.MolToInchiKey(m)[:14] for m in g["m"])
    d = d[~d["ik"].isin(pool_ik)]
    ref = {"ephys": d[d["ephys"] & (d["pEC50"] >= 5)], "flux": d[d["flux"] & (d["pEC50"] >= 5)]}
    for k, v in ref.items():
        print(f"   reference '{k}': {v['std'].nunique()} compounds (EC50 <= 10 uM) in {v['assay_chembl_id'].nunique()} assays; pool compounds removed by InChIKey")
    pf = [MG.GetFingerprint(m) for m in g["m"]]
    res = {}
    for k, v in ref.items():
        if v["std"].nunique() < 20:
            print(f"   '{k}' reference has fewer than 20 compounds: no verdict for it")
            continue
        rf = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in sorted(v["std"].unique())]
        sc = np.array([max(DataStructs.BulkTanimotoSimilarity(f, rf)) for f in pf])
        A = auc(1 - y, sc)
        lo, hi = cl_auc_boot(1 - y, sc, lab, a.n_boot, rng)
        res[k] = (A, lo, hi, sc, rf)
        print(f"   max Tanimoto to '{k}' reference openers, P positive: AUC {A:.3f} [{lo:.3f}, {hi:.3f}]  (median similarity P {np.median(sc[y == 0]):.2f}, H_art {np.median(sc[y == 1]):.2f})")
    if "ephys" in res:
        A, lo, _, _, _ = res["ephys"]
        print(f"\n   GATE part 2 (electrophysiology reference): AUC >= {AUC_GATE} and lower bound > 0.5: {A >= AUC_GATE and lo > 0.5}")
    else:
        print("\n   GATE part 2: not evaluable (electrophysiology reference too small)")
    print("   (the 'flux' reference is a control without gate: similarity to readout-matched openers)")
    return res.get("ephys")


# ------------------------------------------------------------------ part 3
def part3(g, y, R, p2):
    print("\n================ PART 3: annotated shortlist (no gate) ================")
    f = R / "e86_unretested_actives.csv"
    if not f.exists():
        print("   reports/e86_unretested_actives.csv not found: skipped")
        return
    t = pd.read_csv(f).sort_values("BAG8", ascending=False).reset_index(drop=True)
    t["BAG8_rank"] = np.arange(1, len(t) + 1)
    t["BAG8_pct"] = 100 * (1 - (t["BAG8_rank"] - 1) / len(t))
    pf0 = [MG.GetFingerprint(m) for m, yy in zip(g["m"], y) if yy == 0]
    pf1 = [MG.GetFingerprint(m) for m, yy in zip(g["m"], y) if yy == 1]
    rows = []
    for smi in t["smiles"]:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if m is None:
            rows.append({"alerts": "", "sim_P": np.nan, "sim_Hart": np.nan, "sulfonylpyrimidine": False, "sim_ephys": np.nan})
            continue
        fp = MG.GetFingerprint(m)
        rows.append({"alerts": alerts(smi), "sim_P": max(DataStructs.BulkTanimotoSimilarity(fp, pf0)), "sim_Hart": max(DataStructs.BulkTanimotoSimilarity(fp, pf1)),
                     "sulfonylpyrimidine": bool(m.HasSubstructMatch(SULFONYLPYRIMIDINE)),
                     "sim_ephys": max(DataStructs.BulkTanimotoSimilarity(fp, p2[4])) if p2 is not None else np.nan})
    t = pd.concat([t, pd.DataFrame(rows)], axis=1)

    def cat(r):
        if r["sim_Hart"] >= 0.60 and r["sim_Hart"] - r["sim_P"] >= 0.10:
            return "known-artefact analog"
        if r["sim_P"] >= 0.60 and r["sim_P"] - r["sim_Hart"] >= 0.10:
            return "known-clean analog"
        if r["sulfonylpyrimidine"]:
            return "unresolved series (sulfonylpyrimidine)"
        if r["alerts"]:
            return "potential interference (alert)"
        return "no evidence"
    t["review_category"] = t.apply(cat, axis=1)
    t["priority_top50"] = t["BAG8_rank"] <= 50
    t["AID2282_status"] = "not tested (unknown, not negative)"
    t.to_csv(R / "e102_annotated_shortlist.csv", index=False)
    print(f"   wrote reports/e102_annotated_shortlist.csv ({len(t)} compounds); review categories:")
    print(t["review_category"].value_counts().to_string())
    print(f"   top 50 by BAG8: " + ", ".join(f"{k} {v}" for k, v in t.loc[t['priority_top50'], 'review_category'].value_counts().items()))
    print("   E100 purity evidence applies to retested hits; the status of these compounds is unknown.")


# ------------------------------------------------------------------ part 4
def part4(g, y, R, P_, a, rng):
    print("\n================ PART 4: selectivity-style ranking (BAG8 minus artefact model trained on dev retested hits) ================")
    sp = pd.read_csv(P_ / "hts_split.csv")
    cidc = [c for c in sp.columns if c.lower() in ("cid", "pubchem_cid")]
    if not cidc:
        print("   hts_split.csv has no CID column: skipped")
        return
    devc = set(pd.to_numeric(sp.loc[sp["split"] == "dev", cidc[0]], errors="coerce").dropna().astype(int))
    indev = g["cid"].isin(devc).to_numpy()
    n1, n0 = int((indev & (y == 1)).sum()), int((indev & (y == 0)).sum())
    print(f"   training (dev retested hits): H_art {n1}, P {n0}")
    if n1 < 60 or n0 < 60:
        print("   fewer than 60 in a class: stop (no verdict)")
        return
    s = pd.read_csv(R / "e78_scores.csv")
    s = s[s["group"].isin(["P", "H_art"])].reset_index(drop=True)
    # leakage fix (E110): e78_scores rows whose structure is in the training set (dev by CID in the pool) are removed from the test
    from rdkit.Chem.inchi import MolToInchiKey
    tr_keys = set(MolToInchiKey(m)[:14] for m in g.loc[indev, "m"])
    lk = np.array([MolToInchiKey(Chem.MolFromSmiles(x))[:14] in tr_keys for x in s["smi"]])
    print(f"   leakage fix (E110): {int(lk.sum())} test rows are training structures and are removed from the test")
    s = s[~lk].reset_index(drop=True)
    art = (s["group"] == "H_art").to_numpy().astype(int)
    Xtr = np.log1p(counts_fp(list(g.loc[indev, "smi"])))
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(Xtr, y[indev])
    mols = [Chem.MolFromSmiles(x) for x in s["smi"]]
    Xte = np.log1p(counts_fp([Chem.MolToSmiles(m) for m in mols]))
    part_ = clf.decision_function(Xte)
    b = s["BAG8"].to_numpy(float)
    blend = z(b) - z(part_)
    lab = butina_labels(mols)
    A_art, A_b, A_bl = auc(art, part_), auc(1 - art, b), auc(1 - art, blend)
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    inc, pur = [], []
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        if 0 < art[ix].sum() < len(ix):
            inc.append(roc_auc_score(1 - art[ix], blend[ix]) - roc_auc_score(1 - art[ix], b[ix]))
            k = round(50 * len(ix) / len(s))
            pur.append(share_top(art[ix], blend[ix], k) - share_top(art[ix], b[ix], k))
    il, ih = np.percentile(inc, [2.5, 97.5])
    pl, ph = np.percentile(pur, [2.5, 97.5])
    print(f"   non-dev pool: P {int((art == 0).sum())}, H_art {int(art.sum())}; artefact model alone (H_art positive) AUC {A_art:.3f}")
    print(f"   P vs H_art AUC: BAG8 {A_b:.3f}; blend z(BAG8) - z(artefact model) {A_bl:.3f}; increment {A_bl - A_b:+.3f} [{il:+.3f}, {ih:+.3f}]")
    s1, s2 = share_top(art, b, 50), share_top(art, blend, 50)
    print(f"   artefact share in the top 50: BAG8 {100 * s1:.1f} %, blend {100 * s2:.1f} % (difference {100 * (s2 - s1):+.1f} pp [{100 * pl:+.1f}, {100 * ph:+.1f}], descriptive)")
    print(f"\n   GATE part 4: AUC increment >= {INC_GATE} with lower bound > 0: {(A_bl - A_b) >= INC_GATE and il > 0}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="1,2,3,4")
    ap.add_argument("--probe", action="store_true", help="part 1 only: query one compound and print the raw pieces, then stop")
    ap.add_argument("--n-boot", type=int, default=3000)
    ap.add_argument("--pause", type=float, default=0.25)
    a = ap.parse_args()
    ensure_directories()
    R, P_ = DIRS["reports"], DIRS["processed"]
    rng = np.random.default_rng(SEED)
    parts = {int(x) for x in a.parts.split(",")}
    g, y, lab = load_pool(R)
    print(f"pool: P {int((y == 0).sum())}, H_art {int(y.sum())} (unique structures), Butina-0.50 clusters {len(np.unique(lab))}")
    if a.probe:
        part1(g, y, lab, R, a, rng)
        return
    if 1 in parts:
        part1(g, y, lab, R, a, rng)
    p2 = part2(g, y, lab, R, a, rng) if (2 in parts or 3 in parts) else None
    if 3 in parts:
        part3(g, y, R, p2)
    if 4 in parts:
        part4(g, y, R, P_, a, rng)
    print("\n== PRE-DECLARED READINGS (E102): parts 1, 2 and 4 each have one gate (see lines 'GATE part ...'); part 3 has none. Three gated tests, no multiplicity correction: a pass is a lead needing replication. Nothing adopted.")


if __name__ == "__main__":
    main()
