#!/usr/bin/env python
"""
E221 (declared in docs/experiment_log.md BEFORE it is run): ACTIVES AS DECOYS (Chen et al., PLoS One 2019): does the production scoring recognise KCNQ2-type chemistry, or any lipophilic ion-channel-ligand-like / assay-active chemistry? Nothing is trained; no gate moves; production untouched. Scorers: the current production models of E212 (models\\c_production_v2.joblib: bagged production W, the single W that feeds C, C, GF).
Question: if the scorers rate ACTIVES OF UNRELATED ion-channel assays as high as they rate KCNQ2 openers, they recognise generic channel-/assay-active chemistry (or properties), not KCNQ2 chemotypes.
Data (fixed here). Actives are downloaded from PubChem (PUG REST, cached in reports\\e221_pubchem_cache\\): the 'active' compound ids of AIDs 1511 (hERG, signal-increasing mode), 1672 (Kir2.1 inhibitors), 602410 (KCNK3 inhibitors), 488922 (KCNK9 inhibitors), 720551 (hERG qHTS) = UNRELATED (roles declared in E32 before any outcome was seen); AID 2648 (KCNQ1 potentiators) = KCNQ1_POT (a related-target positive control); the compounds active in AIDs 2648, 2156, 2642 (kcnq_family) are removed from the unrelated groups. From each assay up to 100 actives are drawn at random (seed 221, from up to 300 randomly drawn ids with a structure); every compound that is flat-identical (InChIKey block 1) to a dev HTS compound (hts_split.csv dev rows, whatever its label), to a compound of the production pool or to a dev positive is REMOVED (the models saw those). Property-matched decoys, scoring and metrics exactly as E205: B0 (8-property logistic) matched decoys from hts_unused_inactives.csv plus the locked negatives used only as unlabelled library compounds (as E205), 50 per active, caliper 0.10 x std of the B0 score, nearest in the standardised property space (scaler fitted on the pool plus the MLSMR set); cluster-weighted cw-AUC over Butina-0.60 groups of the actives. EVALUABLE per group if >= 70 % of the actives have 50 decoys and the plain B0 check is within [0.42, 0.58].
Reference values already logged: KCNQ2 chemotypes under the E197 models: E205 Lundbeck W 0.997 / C 0.957 / GF 0.825 (cw-AUC against matched decoys; all-active set, 21 compounds); E198 panel (non-openers, 40: W share >= 0.90 0.00, C 0.10).
READING (declared, on the pooled UNREL group, W bagged): W RECOGNISES CHANNEL-LIKE CHEMISTRY if cw-AUC >= 0.90; PARTLY if 0.70-0.90; SPECIFIC TO KCNQ2-TYPE CHEMISTRY if < 0.70 (all only when the group is evaluable; otherwise NOT EVALUABLE and percentiles only). The same three-way reading is printed for C. Also reported: the cw-AUC for each assay and for KCNQ1_POT, the share of actives at percentile >= 0.90 and >= 0.95 against the whole matched-decoy set, the share of the DECOYS at >= 0.90 (base), the median logP of actives and decoys, and the cw-AUC of plain logP (the matched B0 check does not remove everything). Specificity gap = E205 Lundbeck cw-AUC minus the UNREL cw-AUC (W and C).
Predictions (mine, blind): UNREL group evaluable (60 %; HTS actives are lipophilic and may fail the B0 check); W cw-AUC on UNREL 0.55-0.75 (65 %), reading PARTLY (45 %) or SPECIFIC (45 %), RECOGNISES (10 %); C cw-AUC >= W cw-AUC on UNREL (60 %, C carries a GF/similarity component); KCNQ1_POT higher than UNREL by >= 0.05 (65 %).
Caveats: PubChem 'active' labels of single-concentration screens include artefacts and promiscuous compounds, so a high score could mean the model learned assay-artefact chemistry (the KCNQ2 HTS positives are also screen hits), not channel pharmacology; decoys and actives come from the same library (MLSMR), which is what makes the comparison fair; four of the five unrelated assays are inhibitor-mode; the pooled group mixes five targets (per-assay values are shown); AID active lists may include compounds beyond our library (they are used only if their structures are retrievable); network access to PubChem is needed on the first run (cached afterwards).
Refuses to run twice (reports\\e221_result.json) without --force-rescore.
Usage: python scripts\\e221_actives_as_decoys.py --workers 8     (the scoring of the matched decoys takes some time)
"""
from __future__ import annotations
import argparse
import io
import json
import time
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import addcol
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import dev_features, matrix

RDLogger.DisableLog("rdApp.*")
UNREL = {1511: "hERG_signal_increasing", 1672: "Kir2.1_inhib", 602410: "KCNK3_inhib", 488922: "KCNK9_inhib", 720551: "hERG_qHTS"}
KCNQ1 = {2648: "KCNQ1_potentiators"}
FAMILY_EXCL = [2648, 2156, 2642]
PER_ASSAY, DRAW = 100, 300
BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


def http(url, data=None, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data.encode() if data else None, headers={"User-Agent": "kcnq2-project/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            print(f"    fetch retry {k + 1} ({str(e)[:80]})", flush=True)
            time.sleep(2 + 3 * k)
    return None


def active_cids(aid, cache):
    fn = cache / f"aid{aid}_active_cids.txt"
    if fn.exists():
        txt = fn.read_text()
    else:
        txt = http(f"{BASE}/assay/aid/{aid}/cids/TXT?cids_type=active")
        if txt is None:
            return None
        fn.write_text(txt)
    return [int(x) for x in txt.split() if x.strip().isdigit()]


def smiles_of(cids, cache, aid):
    fn = cache / f"aid{aid}_sampled_smiles.csv"
    if fn.exists():
        return pd.read_csv(fn)
    rows = []
    for i in range(0, len(cids), 100):
        batch = cids[i:i + 100]
        txt = http(f"{BASE}/compound/cid/property/CanonicalSMILES/CSV", data="cid=" + ",".join(map(str, batch)))
        if txt is None:
            continue
        df = pd.read_csv(io.StringIO(txt))
        col = [c_ for c_ in df.columns if c_.upper() != "CID"]
        if col:
            rows.append(pd.DataFrame(dict(cid=df["CID"], smiles=df[col[0]])))
        time.sleep(0.3)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["cid", "smiles"])
    out.to_csv(fn, index=False)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--caliper", type=float, default=0.10)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    import joblib
    P, R = DIRS["processed"], DIRS["reports"]
    if (R / "e221_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e221_result.json exists: E221 already ran (--force-rescore needs a logged reason)")
    mp = R.parent / "models" / "c_production_v2.joblib"
    if not mp.exists():
        raise SystemExit("models\\c_production_v2.joblib not found: run scripts\\e212_retrain_pool.py first")
    M = joblib.load(mp)
    pool = list(M["pool"])
    pfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in pool]
    pool_keys = {MolToInchiKey(Chem.MolFromSmiles(s_))[:14] for s_ in pool}
    cache = R / "e221_pubchem_cache"
    cache.mkdir(exist_ok=True)
    rng = np.random.default_rng(221)

    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    dev_keys = set()
    for s_ in dev["smiles_std"]:
        m_ = Chem.MolFromSmiles(s_) if isinstance(s_, str) else None
        if m_ is not None:
            dev_keys.add(MolToInchiKey(m_)[:14])
    dpos_keys = {MolToInchiKey(Chem.MolFromSmiles(s_))[:14] for s_ in M["dpos_smiles"] if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None}
    excl_keys = dev_keys | pool_keys | dpos_keys

    # ---- the PubChem actives ----
    fam = set()
    for aid in FAMILY_EXCL:
        c_ = active_cids(aid, cache)
        print(f"AID {aid}: {0 if c_ is None else len(c_)} active ids (kcnq_family exclusion / KCNQ1 group)", flush=True)
        if c_:
            fam |= set(c_) if aid != 2648 else set()
    groups = {}
    allaids = {**UNREL, **KCNQ1}
    for aid, nm in allaids.items():
        c_ = active_cids(aid, cache)
        if not c_:
            print(f"AID {aid} ({nm}): could not be fetched; group skipped", flush=True)
            continue
        c_ = [x for x in c_ if (aid in KCNQ1 or x not in fam)]
        draw = list(rng.permutation(c_)[:DRAW])
        sm = smiles_of([int(x) for x in draw], cache, aid)
        keep, seen = [], set()
        n_ex = 0
        for s_ in sm["smiles"]:
            m_ = standardize(s_) if isinstance(s_, str) else None
            if m_ is None:
                continue
            k_ = MolToInchiKey(m_)[:14]
            if k_ in seen:
                continue
            if k_ in excl_keys:
                n_ex += 1
                continue
            seen.add(k_)
            keep.append(Chem.MolToSmiles(m_))
            if len(keep) >= PER_ASSAY:
                break
        groups[nm] = keep
        print(f"AID {aid} ({nm}): {len(c_)} actives after exclusion of kcnq_family; sampled structures {len(sm)}; removed as seen by the models {n_ex}; used {len(keep)}", flush=True)
    if not groups:
        raise SystemExit("no PubChem actives could be fetched")
    unrel_names = [v for v in UNREL.values() if v in groups]
    allpos, glabel = [], []
    for nm in list(unrel_names) + [v for v in KCNQ1.values() if v in groups]:
        for s_ in groups[nm]:
            allpos.append(s_)
            glabel.append(nm)
    glabel = np.array(glabel)
    print(f"total actives: {len(allpos)} (UNREL {int(np.isin(glabel, unrel_names).sum())})", flush=True)

    # ---- dev features, B0, MLSMR pool, decoys (as E205) ----
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep_cols = np.where((counts > 0).sum(axis=0) >= 10)[0]
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi: b0.decision_function(scal.transform(props(list(smi))))
    mls = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            mls.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    mls = list(dict.fromkeys(mls + locked))
    print(f"MLSMR pool {len(mls)}", flush=True)
    mls_props = props(mls)
    mls_b = b0s(mls)
    sc_all = StandardScaler().fit(np.vstack([props(pool), mls_props]))
    z_mls = sc_all.transform(mls_props)
    zk, bk = sc_all.transform(props(allpos)), b0s(allpos)
    own = []
    for j in range(len(allpos)):
        cand = np.where(np.abs(mls_b - bk[j]) <= a.caliper * mls_b.std())[0]
        own.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zk[j], axis=1))[:50]])
    union = sorted({int(i) for j in range(len(allpos)) if own[j] is not None for i in own[j]})
    dsmi = [mls[i] for i in union]
    pos_in = {i: k for k, i in enumerate(union)}
    print(f"scoring {len(allpos)} actives and {len(dsmi)} matched decoys with the E212 production models ...", flush=True)

    lgit = lambda p_: np.log(np.clip(p_, 1e-6, 1 - 1e-6) / (1 - np.clip(p_, 1e-6, 1 - 1e-6)))
    lg = lambda p_: np.log(np.clip(p_, 0.005, 0.995) / (1 - np.clip(p_, 0.005, 0.995)))
    pct_of = lambda srt, v: (np.searchsorted(srt, v, "left") + np.searchsorted(srt, v, "right")) / (2.0 * len(srt))

    def member_logits(ms, Xm):
        Z = addcol(Xm, np.zeros(Xm.shape[0]))
        return np.vstack([lgit(m.predict_proba(Z)[:, 1]) for m in ms])

    from gf_followup_eval import GF
    gf = GF(R, a.workers)
    dpos_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in M["dpos_smiles"] if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None]

    def score(smiles):
        cc, dd = compute_features(list(smiles), a.workers)
        Xn = matrix(cc, dd, keep_cols)
        lwB = member_logits(M["prodB"], Xn).mean(axis=0)
        pwB = pct_of(M["wB_srt"], lwB)
        lw = member_logits(M["prod"], Xn).mean(axis=0)
        pw = pct_of(M["w_srt"], lw)
        Ls = member_logits(M["subs"], Xn)
        u = np.std([pct_of(M["mem_srts"][i_], Ls[i_]) for i_ in range(Ls.shape[0])], axis=0)
        g_raw = np.asarray(gf(list(smiles)), float)
        pg = np.where(np.isfinite(g_raw), pct_of(M["g_sorted"], g_raw), 0.5)
        fps = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in smiles]
        mh = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, dpos_fp)) for f_ in fps])
        ml = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, pfp)) for f_ in fps])
        lw_, lgf = lg(pw), lg(pg)
        F = np.c_[lw_, lgf, mh, ml, u, lw_ * ml, lgf * (mh - ml)]
        cm = M["meta"].decision_function(M["sc_m"].transform(F))
        return dict(Wbag=pwB, Wsingle=pw, C=pct_of(M["c_srt"], cm), GF=pg, Craw=cm, lwB=lwB)

    Sp, Sd = score(allpos), score(dsmi)
    logp_pos = np.array([Crippen.MolLogP(Chem.MolFromSmiles(s_)) for s_ in allpos])
    logp_mls = np.array([Crippen.MolLogP(Chem.MolFromSmiles(mls[i])) for i in union])
    arms = {"W (bagged, production)": "Wbag", "C": "C", "GF": "GF"}
    res = {}

    def eval_group(name, idx):
        idx = np.array(idx)
        pos_s = [allpos[i] for i in idx]
        lab_, _ = butina(pos_s, 0.60)
        ok = np.array([own[i] is not None for i in idx])
        b0p = float(np.mean([share(bk[i], mls_b[own[i]]) for i in idx[ok]])) if ok.any() else float("nan")
        evalble = ok.sum() >= 0.7 * len(idx) and ok.any() and 0.42 <= b0p <= 0.58
        r = dict(n=int(len(idx)), matched=int(ok.sum()), B0_plain=b0p, evaluable=bool(evalble), groups=int(len(np.unique(lab_))))
        idk = np.where(ok)[0]
        for nm_, k_ in arms.items():
            sh = np.array([share(Sp[k_][i], Sd[k_][[pos_in[q] for q in own[i]]]) if own[i] is not None else np.nan for i in idx])
            r["cw_" + k_] = cw_mean(sh, lab_, idk) if len(idk) else float("nan")
            r["ge90_" + k_] = float((Sp[k_][idx] >= 0.90).mean())
            r["ge95_" + k_] = float((Sp[k_][idx] >= 0.95).mean())
        shl = np.array([share(logp_pos[i], logp_mls[[pos_in[q] for q in own[i]]]) if own[i] is not None else np.nan for i in idx])
        r["cw_logP"] = cw_mean(shl, lab_, idk) if len(idk) else float("nan")
        r["median_logP_actives"] = float(np.median(logp_pos[idx]))
        res[name] = r
        print(f"{name:26s} n {r['n']:4d} matched {r['matched']:4d} B0 {b0p:.3f} evaluable {evalble}  cw-AUC W {r['cw_Wbag']:.3f}  C {r['cw_C']:.3f}  GF {r['cw_GF']:.3f}  logP {r['cw_logP']:.3f} | W>=0.90 {r['ge90_Wbag']:.2f} C>=0.90 {r['ge90_C']:.2f}", flush=True)

    print("\ncw-AUC against 50 matched MLSMR decoys per active (cluster-weighted)")
    ui = np.where(np.isin(glabel, unrel_names))[0]
    eval_group("UNREL_pooled", ui)
    for nm in unrel_names + [v for v in KCNQ1.values() if v in groups]:
        ii = np.where(glabel == nm)[0]
        if len(ii) >= 10:
            eval_group(nm, ii)
    res["decoy_share_ge90"] = {k_: float((Sd[k_] >= 0.90).mean()) for k_ in ("Wbag", "C", "GF")}
    res["decoy_median_logP"] = float(np.median(logp_mls))
    print(f"\nmatched decoys (n {len(dsmi)}): share >= 0.90 W {res['decoy_share_ge90']['Wbag']:.2f}, C {res['decoy_share_ge90']['C']:.2f}, GF {res['decoy_share_ge90']['GF']:.2f}; median logP {res['decoy_median_logP']:.2f} (UNREL actives {res['UNREL_pooled']['median_logP_actives']:.2f})")
    u_ = res["UNREL_pooled"]

    def three(v):
        return "RECOGNISES CHANNEL-LIKE CHEMISTRY" if v >= 0.90 else ("PARTLY" if v >= 0.70 else "SPECIFIC TO KCNQ2-TYPE CHEMISTRY")

    if not u_["evaluable"]:
        reading = f"NOT EVALUABLE (matched {u_['matched']} of {u_['n']}, B0 plain {u_['B0_plain']:.3f}): percentiles only; W share >= 0.90 {u_['ge90_Wbag']:.2f}, C {u_['ge90_C']:.2f}"
    else:
        reading = f"W {three(u_['cw_Wbag'])} (cw-AUC {u_['cw_Wbag']:.3f}); C {three(u_['cw_C'])} ({u_['cw_C']:.3f}); specificity gap against E205 Lundbeck: W {0.997 - u_['cw_Wbag']:+.3f}, C {0.957 - u_['cw_C']:+.3f}"
    res["reading"] = reading
    print("READING (as declared): " + reading)
    pd.DataFrame(dict(group=glabel, smiles=allpos, logP=logp_pos, pctW=Sp["Wbag"], pctC=Sp["C"], pctGF=Sp["GF"])).to_csv(R / "e221_scores.csv", index=False)
    (R / "e221_result.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote reports\\e221_scores.csv, e221_result.json")


if __name__ == "__main__":
    main()
