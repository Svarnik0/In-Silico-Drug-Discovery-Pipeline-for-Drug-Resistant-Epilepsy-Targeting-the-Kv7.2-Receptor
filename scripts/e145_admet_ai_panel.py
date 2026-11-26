#!/usr/bin/env python
"""
E145 (declared in docs/experiment_log.md BEFORE it is run): face-validity panel for ADMET-AI (Chemprop-RDKit, TDC endpoints) as a possible stand-in for the parked safety filters (BBB retrain not accepted E42; P-gp model out of domain E43; DILI unrepaired; BCRP unrepaired).
STANDALONE: no project imports; run it in a SEPARATE conda environment (admet-ai pins its own chemprop/torch versions and could break the chemprop-2/CheMeleon environment used for GF):
    conda create -n admet python=3.10 -y ; conda activate admet ; pip install admet-ai pandas scikit-learn rdkit
    python scripts\\e145_admet_ai_panel.py [--candidates path.csv] [--n-boot 5000]
Panel: 36 well-known drugs (BBB 16 penetrant vs 10 restricted; P-gp inhibition 5 vs 11; DILI 8 vs 7) written from my own knowledge (SMILES validated with RDKit; labels are literature-level, NOT curated; a chemist must check them). Endpoints (ADMET-AI / TDC names, matched by substring and printed): BBB_Martins (brain penetrant CNS drugs vs peripherally restricted drugs), Pgp_Broccatelli (NOTE: this endpoint is P-gp INHIBITION, not efflux-substrate status; inhibitors vs non-inhibitors), DILI (hepatotoxic vs not). BCRP is not an ADMET-AI endpoint, so the BCRP filter stays unrepaired regardless of this run.
Gates (fixed now): per endpoint, AUC of the predicted probability on the panel; the endpoint is FACE-VALID if the AUC point estimate >= its threshold AND the lower bound of a 95 % bootstrap interval (5,000 resamples within class) is > 0.5. Thresholds: BBB >= 0.80, Pgp-inhibition >= 0.80, DILI >= 0.70.
Readings: PANEL ACCEPTABLE AS A SCREEN FOR OBVIOUS FAILURES (BBB and DILI face-valid; Pgp reported separately); PARTLY (exactly one of BBB, DILI face-valid); NOT ACCEPTED (neither). A pass says only that the tool is sensible on well-known drugs, many of which are probably in its TDC training sets (so this is NOT a test of generalisation to the project's chemotypes) and it cannot say whether the shortlist compounds are inside its domain: ADMET-AI has no applicability-domain flag. The optional --candidates file (column 'smiles') gets predictions plus max Tanimoto similarity to the panel as a crude closeness indicator, descriptive only. Nothing is adopted from this run; the shortlist stays unfinished until a gate on the project's own chemotypes exists.
Predictions: BBB face-valid ~65 %; Pgp-inhibition ~50 %; DILI ~35 % (DILI labels are noisy even for known drugs); ACCEPTABLE ~25 %, PARTLY ~50 %, NOT ACCEPTED ~25 %.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.metrics import roc_auc_score

SEED = 2026
# name, smiles, BBB (1 penetrant / 0 restricted / None), PGP inhibitor (1/0/None), DILI (1/0/None)
PANEL = [
    ("carbamazepine", "NC(=O)N1c2ccccc2C=Cc2ccccc21", 1, 0, None),
    ("phenytoin", "O=C1NC(=O)C(c2ccccc2)(c2ccccc2)N1", 1, None, None),
    ("valproic acid", "CCCC(CCC)C(=O)O", 1, None, 1),
    ("lamotrigine", "Nc1nnc(-c2cccc(Cl)c2Cl)c(N)n1", 1, 0, None),
    ("diazepam", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21", 1, 0, None),
    ("clonazepam", "O=C1CN=C(c2ccccc2Cl)c2cc([N+](=O)[O-])ccc2N1", 1, None, None),
    ("levetiracetam", "CC[C@H](N1CCCC1=O)C(N)=O", 1, 0, 0),
    ("lacosamide", "COC[C@@H](NC(C)=O)C(=O)NCc1ccccc1", 1, None, None),
    ("zonisamide", "NS(=O)(=O)Cc1noc2ccccc12", 1, None, None),
    ("oxcarbazepine", "NC(=O)N1c2ccccc2CC(=O)c2ccccc21", 1, None, None),
    ("ethosuximide", "CCC1(C)CC(=O)NC1=O", 1, None, None),
    ("retigabine", "CCOC(=O)Nc1ccc(NCc2ccc(F)cc2)cc1N", 1, None, None),
    ("fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1", 1, None, None),
    ("haloperidol", "OC1(c2ccc(Cl)cc2)CCN(CCCC(=O)c2ccc(F)cc2)CC1", 1, None, None),
    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", 1, 0, 0),
    ("propranolol", "CC(C)NCC(O)COc1cccc2ccccc12", 1, 0, None),
    ("atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", 0, 0, 0),
    ("fexofenadine", "CC(C)(C(=O)O)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1", 0, None, None),
    ("cetirizine", "OC(=O)COCCN1CCN(CC1)C(c1ccccc1)c1ccc(Cl)cc1", 0, None, None),
    ("loperamide", "CN(C)C(=O)C(CCN1CCC(O)(CC1)c1ccc(Cl)cc1)(c1ccccc1)c1ccccc1", 0, None, None),
    ("penicillin G", "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O", 0, 0, 0),
    ("domperidone", "O=C1Nc2ccccc2N1CCCN1CCC(CC1)n1c(=O)[nH]c2cc(Cl)ccc21", 0, None, None),
    ("furosemide", "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl", 0, 0, 0),
    ("metformin", "CN(C)C(=N)N=C(N)N", 0, 0, 0),
    ("ranitidine", "CNC(=C[N+](=O)[O-])NCCSCc1ccc(CN(C)C)o1", 0, None, None),
    ("hydrochlorothiazide", "NS(=O)(=O)c1cc2c(cc1Cl)NCNS2(=O)=O", 0, 0, 0),
    ("verapamil", "COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC", None, 1, None),
    ("quinidine", "COc1ccc2nccc([C@@H](O)[C@@H]3C[C@@H]4CCN3C[C@@H]4C=C)c2c1", None, 1, None),
    ("amiodarone", "CCCCc1oc2ccccc2c1C(=O)c1cc(I)c(OCCN(CC)CC)c(I)c1", None, 1, 1),
    ("ketoconazole", "CC(=O)N1CCN(CC1)c1ccc(OC[C@H]2CO[C@@](Cn3ccnc3)(O2)c2ccc(Cl)cc2Cl)cc1", None, 1, 1),
    ("tamoxifen", "CC/C(=C(\\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1", None, 1, None),
    ("acetaminophen", "CC(=O)Nc1ccc(O)cc1", None, None, 1),
    ("isoniazid", "NNC(=O)c1ccncc1", None, None, 1),
    ("diclofenac", "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl", None, None, 1),
    ("flutamide", "CC(C)C(=O)Nc1ccc([N+](=O)[O-])c(C(F)(F)F)c1", None, None, 1),
    ("tolcapone", "Cc1ccc(cc1)C(=O)c1cc(O)c(O)c([N+](=O)[O-])c1", None, None, 1),
]
ENDPOINTS = {"BBB": ("BBB_Martins", 2, 0.80), "PGP_INHIBITION": ("Pgp_Broccatelli", 3, 0.80), "DILI": ("DILI", 4, 0.70)}


def auc_ci(y, s, n_boot, seed=SEED):
    y, s = np.asarray(y, int), np.asarray(s, float)
    a = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    p, n = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    bs = []
    for _ in range(n_boot):
        i = np.r_[rng.choice(p, len(p)), rng.choice(n, len(n))]
        bs.append(roc_auc_score(y[i], s[i]))
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def face_valid(a, lo, thr):
    return bool(a >= thr and lo > 0.5)


def reading(valid):
    nb = valid.get("BBB", False) + valid.get("DILI", False)
    return "PANEL ACCEPTABLE AS A SCREEN FOR OBVIOUS FAILURES" if nb == 2 else "PARTLY" if nb == 1 else "NOT ACCEPTED"


def find_col(cols, key):
    hit = [c for c in cols if c == key]
    if hit:
        return hit[0]
    hit = [c for c in cols if key.lower() in c.lower() and "percentile" not in c.lower()]
    return hit[0] if hit else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--candidates", default=None)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    for n, s, *_ in PANEL:
        if Chem.MolFromSmiles(s) is None:
            raise SystemExit(f"bad panel SMILES: {n}")
    try:
        from admet_ai import ADMETModel
        model = ADMETModel()
        probe = model.predict(smiles=["CCO", "c1ccccc1C(=O)N"])
    except Exception as e:  # noqa
        raise SystemExit(f"PREFLIGHT FAILED: admet-ai not usable ({type(e).__name__}: {e}). Install it in a separate environment: pip install admet-ai. Send this message; do not run further.")
    cols = list(probe.columns)
    print(f"admet-ai columns: {len(cols)} (first 12: {cols[:12]})")
    smiles = [p[1] for p in PANEL]
    pred = model.predict(smiles=smiles)
    pred.index = range(len(PANEL))
    out, valid = {}, {}
    for ep, (key, j, thr) in ENDPOINTS.items():
        c = find_col(cols, key)
        if c is None:
            print(f"{ep}: column '{key}' NOT FOUND in the tool output -> not evaluated")
            out[ep] = dict(status="not found")
            valid[ep] = False
            continue
        idx = [i for i, p in enumerate(PANEL) if p[j] is not None]
        y = np.array([PANEL[i][j] for i in idx], int)
        s = pred.loc[idx, c].to_numpy(float)
        if y.sum() < 5 or (len(y) - y.sum()) < 5:
            print(f"{ep}: too few per class ({int(y.sum())}/{int(len(y) - y.sum())}) -> not evaluated")
            out[ep] = dict(status="too few")
            valid[ep] = False
            continue
        au, lo, hi = auc_ci(y, s, a.n_boot)
        ok = face_valid(au, lo, thr)
        valid[ep] = ok
        out[ep] = dict(column=c, n_pos=int(y.sum()), n_neg=int(len(y) - y.sum()), auc=au, lo=lo, hi=hi, threshold=thr, face_valid=ok)
        print(f"{ep:15s} ({c}) n {int(y.sum())}+/{int(len(y) - y.sum())}-  AUC {au:.3f} [{lo:.3f}, {hi:.3f}]  needs >= {thr:.2f} and lower bound > 0.50: {ok}")
        wrong = [(PANEL[i][0], round(float(pred.loc[i, c]), 2), PANEL[i][j]) for i in idx if (pred.loc[i, c] >= 0.5) != bool(PANEL[i][j])]
        print(f"   misclassified at 0.5 (name, p, label): {wrong}")
    rd = reading(valid)
    print(f"\nREADING (as declared): {rd}  [P-gp inhibition reported separately: {valid.get('PGP_INHIBITION')}]")
    print("BCRP is not covered by this tool; the BCRP filter stays unrepaired.")
    R = Path(a.out)
    R.mkdir(exist_ok=True)
    (R / "e145_result.json").write_text(json.dumps(dict(reading=rd, endpoints=out), default=float))
    if a.candidates:
        cand = pd.read_csv(a.candidates)
        col = [c for c in cand.columns if c.lower() in ("smiles", "smiles_std", "smi")][0]
        cs = [s for s in cand[col].dropna().astype(str) if Chem.MolFromSmiles(s) is not None]
        pr = model.predict(smiles=cs)
        fpp = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in smiles]
        sims = [max(DataStructs.BulkTanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048), fpp)) for s in cs]
        keep = [find_col(cols, k[0]) for k in ENDPOINTS.values()]
        d = pr[[k for k in keep if k]].copy()
        d.insert(0, "smiles", cs)
        d["max_sim_to_panel"] = sims
        d.to_csv(R / "e145_candidate_predictions.csv", index=False)
        print(f"candidates: {len(cs)} scored; median max similarity to the panel {np.median(sims):.2f} (descriptive; ADMET-AI gives no domain flag) -> {R / 'e145_candidate_predictions.csv'}")


if __name__ == "__main__":
    main()
