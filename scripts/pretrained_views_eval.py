#!/usr/bin/env python
"""
E69: pretrained embeddings and graph networks as additional views for C2. Declared in docs/experiment_log.md BEFORE this script was run. Needs extra packages (see below); runs what is available.
Candidates (HTS dev training only; patent positives never trained on): EMB = frozen DeepChem/ChemBERTa-77M-MTR embeddings (mean-pooled) + the frozen C2 HistGradientBoosting recipe;
G0 = chemprop D-MPNN from scratch on all dev positives + 15,000 random dev negatives (40 epochs, seed 2026); GF = the same initialised from the CheMeleon foundation model.
Ensembles judged: EN_k = mean of C2 and model k after standardising each model's logits by its mean/std over the MLSMR decoy pool. Control CTRL2 = C2 + one stratified-bootstrap C2 model (same standardisation).
Icagen (80 positives), 50 own matched decoys (E62 allocation), cluster-weighted share outscored, paired series bootstrap; lower bounds at the 0.83rd percentile (Bonferroni over 3 candidates).
Gates per candidate: (a) EN_k - C2 >= +0.03 (lower bound > 0); (b) EN_k - CTRL2 >= +0.02 (lower bound > 0); (c) HTS check: EMB 5-fold out-of-fold AUC, graph models one held-out fold (fold 0), ensemble minus C2 >= -0.01;
(d) Angelini once per candidate that passes (a)-(c): pooled over sets with B0 plain <= 0.58, EN_k - C2 > 0 and EN_k - CTRL2 > 0. Matching check on Icagen: B0 plain <= 0.58.
E69b (--followup): the embedding model ALONE against a bagged-C2 control, a style-preference check and a MEDCHEM-decoy robustness check, then the Angelini confirmation once (see the log).
Install (on your machine, inside the kcnq2_project environment):  pip install torch transformers   and   pip install -U chemprop      (CPU builds are fine; the first run downloads the models).
Usage: python scripts/pretrained_views_eval.py [--workers 8] [--n-boot 5000] [--per-pos 50] [--only emb,g0,gf] [--quick]     (allow several hours; embeddings and graph training are cached)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import shutil
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import FILES, build_decoys, load_smiles
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
MG_ = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
EMB_MODEL = "DeepChem/ChemBERTa-77M-MTR"
N_NEG = 15000
EPOCHS = 40


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def boot_q(x, cl, idx, n, rng, q):
    cs = np.unique(cl[idx])
    per = {c: x[idx][cl[idx] == c].mean() for c in cs}
    out = [np.mean([per[c] for c in rng.choice(cs, len(cs), replace=True)]) for _ in range(n)]
    return float(np.percentile(out, q))


def have(mod):
    return importlib.util.find_spec(mod) is not None


# ---------------- embeddings ----------------
class Embedder:
    def __init__(self, cache_path, workers):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(workers)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(EMB_MODEL)
        self.mod = AutoModel.from_pretrained(EMB_MODEL).eval()
        self.path = cache_path
        self.cache = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {}

    def __call__(self, smiles):
        todo = [s for s in dict.fromkeys(smiles) if s not in self.cache]
        for i in range(0, len(todo), 64):
            b = todo[i:i + 64]
            enc = self.tok(b, padding=True, truncation=True, max_length=256, return_tensors="pt")
            with self.torch.no_grad():
                h = self.mod(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1)
            v = ((h * m).sum(1) / m.sum(1)).numpy().astype(np.float32)
            for s, e in zip(b, v):
                self.cache[s] = e
            if (i // 64) % 100 == 0:
                print(f"   embedded {i + len(b)} / {len(todo)}")
        if todo:
            pickle.dump(self.cache, open(self.path, "wb"))
        return np.vstack([self.cache[s] for s in smiles])


# ---------------- chemprop (command line) ----------------
def chemprop_cmd():
    exe = shutil.which("chemprop")
    return [exe] if exe else [sys.executable, "-m", "chemprop.cli.main"]


def helptext(sub):
    r = subprocess.run(chemprop_cmd() + [sub, "--help"], capture_output=True, text=True)
    return r.stdout + r.stderr


def pick(text, options):
    for o in options:
        if o in text:
            return o
    raise RuntimeError(f"none of {options} found in this chemprop version's help; please send me the output of 'chemprop train --help' and 'chemprop predict --help'")


def run(cmd):
    # torch >= 2.6 refuses to load Lightning checkpoints (weights_only=True); these are files this run just wrote (or the CheMeleon foundation file), so allow the old behaviour for the chemprop subprocess only
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"})
    if r.returncode != 0:
        raise RuntimeError("command failed: " + " ".join(cmd) + "\n" + (r.stderr or r.stdout)[-1500:])
    return r


class Gnn:
    def __init__(self, tag, foundation, workdir, epochs, workers):
        self.tag, self.foundation, self.dir, self.epochs, self.workers = tag, foundation, workdir, epochs, workers
        self.model_dir = None

    def train(self, smiles, labels, name):
        th, ph = helptext("train"), helptext("predict")
        if self.foundation and "from-foundation" not in th:
            raise RuntimeError("this chemprop version has no --from-foundation option (try: pip install -U chemprop)")
        csv = self.dir / f"{name}_train.csv"
        pd.DataFrame({"smiles": smiles, "label": labels}).to_csv(csv, index=False)
        out = self.dir / f"{name}_model"
        cmd = chemprop_cmd() + ["train", pick(th, ["--data-path", "-i"]), str(csv), "--smiles-columns", "smiles", "--target-columns", "label", "--task-type", "classification",
                                "--epochs", str(self.epochs), pick(th, ["--output-dir", "--save-dir"]), str(out), "--data-seed", str(SEED), "--pytorch-seed", str(SEED), "--num-workers", "0"]
        if self.foundation:
            cmd += ["--from-foundation", "CheMeleon"]
        print("   running:", " ".join(cmd))
        run(cmd)
        self.model_dir = out
        self.ph = ph

    def predict(self, smiles, name):
        csv = self.dir / f"{name}_{self.tag}_in.csv"
        pd.DataFrame({"smiles": list(smiles)}).to_csv(csv, index=False)
        pred = self.dir / f"{name}_{self.tag}_pred.csv"
        cmd = chemprop_cmd() + ["predict", pick(self.ph, ["--test-path", "-i"]), str(csv), "--smiles-columns", "smiles", "--model-paths", str(self.model_dir),
                                pick(self.ph, ["--preds-path", "--output"]), str(pred), "--num-workers", "0"]
        run(cmd)
        d = pd.read_csv(pred)
        c = "label" if "label" in d.columns else [x for x in d.columns if x != "smiles"][-1]
        return logit(d[c].to_numpy())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--only", default="emb,g0,gf")
    ap.add_argument("--followup", action="store_true", help="E69b: EMB alone vs a bagged control and style checks")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    epochs, n_neg = EPOCHS, N_NEG
    if a.quick:
        par["iters"] = min(par["iters"], 30)
        epochs, n_neg = 2, 2000
    rng = np.random.default_rng(SEED)
    want = ["emb"] if a.followup else [x.strip() for x in a.only.split(",")]

    # ---------------- availability ----------------
    avail = {}
    if "emb" in want:
        avail["EMB"] = have("torch") and have("transformers")
    if "g0" in want or "gf" in want:
        gnn_ok = have("torch") and (shutil.which("chemprop") is not None or have("chemprop"))
        if "g0" in want:
            avail["G0"] = gnn_ok
        if "gf" in want:
            avail["GF"] = gnn_ok
    for k, v in avail.items():
        print(f"{k}: {'available' if v else 'NOT available (install torch / transformers / chemprop, see the docstring); not run'}")
    cands = [k for k, v in avail.items() if v]
    if not cands:
        raise SystemExit("No candidate can run: install the packages first.")

    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    c2 = fit(X, y, par)
    r_ = np.random.default_rng(SEED + 900)
    bi = np.r_[r_.choice(np.where(y == 1)[0], int(y.sum())), r_.choice(np.where(y == 0)[0], int((y == 0).sum()))]
    boot_c2 = fit(X[bi], y[bi], par)
    feats = lambda smi: matrix(*compute_features(list(smi), a.workers), keep)
    workdir = R / "e69_work"
    workdir.mkdir(exist_ok=True)

    # ---------------- candidate models ----------------
    emb, emb_model = None, None
    if "EMB" in cands:
        print("\nEmbedding with " + EMB_MODEL)
        emb = Embedder(R / "e69_emb_cache.pkl", a.workers)
        E_dev = emb(list(dev["smiles_std"]))
        emb_model = fit(E_dev, y, par)
    gnn = {}
    rs = np.random.default_rng(SEED + 5)
    neg_idx = np.where(y == 0)[0]
    gsel = np.r_[np.where(y == 1)[0], rs.choice(neg_idx, min(n_neg, len(neg_idx)), replace=False)]
    for k in ("G0", "GF"):
        if k in cands:
            print(f"\nTraining {k} on {len(gsel)} dev compounds ({int(y[gsel].sum())} positives)")
            g = Gnn(k, k == "GF", workdir, epochs, a.workers)
            try:
                g.train(list(dev["smiles_std"].iloc[gsel]), y[gsel], f"{k}_full")
                gnn[k] = g
            except Exception as e:
                print(f"{k}: FAILED to train ({e}); reported as not run")
    cands = [k for k in cands if k == "EMB" or k in gnn]
    if not cands:
        raise SystemExit("No candidate could be trained; see the messages above.")

    def single_logits(smiles, name):
        smiles = list(smiles)
        s = {"C2": logit(c2.predict_proba(feats(smiles))[:, 1]), "BOOT": logit(boot_c2.predict_proba(feats(smiles))[:, 1])}
        if "EMB" in cands:
            s["EMB"] = logit(emb_model.predict_proba(emb(smiles))[:, 1])
        for k, g in gnn.items():
            s[k] = g.predict(smiles, name)
        return s

    # ---------------- pool, decoys, B0 ----------------
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm = props(pool)
    print(f"\nScoring the decoy pool ({len(pool)}) ...")
    SP = single_logits(pool, "pool")
    mu, sd = {k: v.mean() for k, v in SP.items()}, {k: v.std() + 1e-9 for k, v in SP.items()}
    z = lambda S: {k: (v - mu[k]) / sd[k] for k, v in S.items()}
    ens = lambda S: {**{f"EN_{k}": (S["C2"] + S[k]) / 2 for k in cands}, "CTRL2": (S["C2"] + S["BOOT"]) / 2, "C2": S["C2"], **{k: S[k] for k in cands}}
    S_pool = ens(z(SP))
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi: b0.decision_function(scal.transform(props(list(smi))))
    b_pool = b0s(pool)

    def per_pos(pos, own, S):
        idx = np.arange(len(pos))
        per = {k: np.array([share(S[k][i], S_pool[k][own[i]]) for i in idx]) for k in S}
        bp = b0s(pos)
        per["B0"] = np.array([share(bp[i], b_pool[own[i]]) for i in idx])
        return per

    def summarize(name, per, labels, idx):
        r = {k: cw_mean(per[k], labels, idx) for k in per if k != "B0"}
        r["B0"], r["b0_plain"] = cw_mean(per["B0"], labels, idx), float(per["B0"][idx].mean())
        print(f"{name:22s} n {len(idx):3d} series {len(np.unique(labels[idx])):2d}  C2 {r['C2']:.3f}  " + "  ".join(f"{k} {r[k]:.3f}" for k in cands) + f"  CTRL2 {r['CTRL2']:.3f}  B0 {r['B0']:.3f} (plain {r['b0_plain']:.3f})")
        for k in cands:
            e = f"EN_{k}"
            r[e + "-C2"], r[e + "-CTRL2"] = cw_mean(per[e] - per["C2"], labels, idx), cw_mean(per[e] - per["CTRL2"], labels, idx)
            r[e + "-C2_lb"] = boot_q(per[e] - per["C2"], labels, idx, a.n_boot, rng, 100 * 0.025 / 3)
            r[e + "-CTRL2_lb"] = boot_q(per[e] - per["CTRL2"], labels, idx, a.n_boot, rng, 100 * 0.025 / 3)
            print(f"{'':22s} {e}: -C2 {r[e + '-C2']:+.3f} (lower {r[e + '-C2_lb']:+.3f})   -CTRL2 {r[e + '-CTRL2']:+.3f} (lower {r[e + '-CTRL2_lb']:+.3f})")
        r["CTRL2-C2"] = cw_mean(per["CTRL2"] - per["C2"], labels, idx)
        print(f"{'':22s} CTRL2 - C2 {r['CTRL2-C2']:+.3f}")
        return r

    def followup():
        from style_matched_eval import build_decoys_m2
        print("\n== E69b follow-up: EMB alone ==")
        marker = R / "e69_EMBALONE_confirmation_done.json"
        c_ = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
        src_, smi_ = col(c_, "source"), col(c_, "smiles", "bindingdb_smiles", "smiles_std")
        c_ = c_[c_[src_].isin(PASSED)]
        if "new_positive" in c_.columns:
            c_ = c_[c_["new_positive"].str.lower().isin(["true", "1", "yes"])]
        ic_ = list(c_[c_[smi_].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi_].drop_duplicates())
        lab_ = butina(ic_)[0]
        members = []
        for i in range(8):
            r_ = np.random.default_rng(SEED + 700 + i)
            bi_ = np.r_[r_.choice(np.where(y == 1)[0], int(y.sum())), r_.choice(np.where(y == 0)[0], int((y == 0).sum()))]
            members.append(fit(X[bi_], y[bi_], par))
        print("Fitted the 8-member bootstrap bag (E68 seeds)")

        def logits_for(smiles):
            smiles = list(smiles)
            Xs = feats(smiles)
            return {"C2": logit(c2.predict_proba(Xs)[:, 1]), "EMB": logit(emb_model.predict_proba(emb(smiles))[:, 1]),
                    "BAG8": np.mean([logit(m.predict_proba(Xs)[:, 1]) for m in members], axis=0)}

        S_mls = logits_for(pool)
        keys3 = ("C2", "EMB", "BAG8")

        def shares3(pos, own, S, Sp, bpool_):
            idx_ = np.arange(len(pos))
            per_ = {k: np.array([share(S[k][i], Sp[k][own[i]]) for i in idx_]) for k in keys3}
            bp_ = b0s(pos)
            per_["B0"] = np.array([share(bp_[i], bpool_[own[i]]) for i in idx_])
            return per_

        def summ(name, per_, labels_, idx_):
            r = {k: cw_mean(per_[k], labels_, idx_) for k in keys3 + ("B0",)}
            r["b0_plain"] = float(per_["B0"][idx_].mean())
            for nm, v, w in (("EMB-C2", "EMB", "C2"), ("EMB-BAG8", "EMB", "BAG8"), ("BAG8-C2", "BAG8", "C2")):
                r[nm] = cw_mean(per_[v] - per_[w], labels_, idx_)
                r[nm + "_ci"] = boot(per_[v], labels_, idx_, a.n_boot, rng, w=per_[w])
            print(f"{name:26s} n {len(idx_):3d}  C2 {r['C2']:.3f}  EMB {r['EMB']:.3f}  BAG8 {r['BAG8']:.3f}  B0 {r['B0']:.3f} (plain {r['b0_plain']:.3f})")
            print(f"{'':26s} EMB-C2 {r['EMB-C2']:+.3f} [{r['EMB-C2_ci'][0]:+.3f}, {r['EMB-C2_ci'][1]:+.3f}]   EMB-BAG8 {r['EMB-BAG8']:+.3f} [{r['EMB-BAG8_ci'][0]:+.3f}, {r['EMB-BAG8_ci'][1]:+.3f}]   BAG8-C2 {r['BAG8-C2']:+.3f} [{r['BAG8-C2_ci'][0]:+.3f}, {r['BAG8-C2_ci'][1]:+.3f}]")
            return r

        out_ = {}
        # (a), (b): Icagen vs MLSMR decoys
        own_, _ = build_decoys(ic_, pool, pm, a.per_pos)
        r_ic = summ("Icagen vs MLSMR decoys", shares3(ic_, own_, logits_for(ic_), S_mls, b_pool), lab_, np.arange(len(ic_)))
        match_ok = r_ic["b0_plain"] <= 0.58
        ga = match_ok and r_ic["EMB-C2"] >= 0.03 and r_ic["EMB-C2_ci"][0] > 0
        gb = match_ok and r_ic["EMB-BAG8"] >= 0.02 and r_ic["EMB-BAG8_ci"][0] > 0
        out_["icagen_mlsmr"] = r_ic

        # (c): HTS out-of-fold, EMB alone
        gcol_ = [x for x in dev.columns if "cluster" in x.lower()]
        groups_ = pd.factorize(dev[gcol_[0]])[0] if gcol_ else pd.factorize(dev["smiles_std"])[0]
        o_c2, o_em = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, groups_):
            o_c2[te] = logit(fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1])
            o_em[te] = logit(fit(E_dev[tr], y[tr], par).predict_proba(E_dev[te])[:, 1])
        a_c, a_e = roc_auc_score(y, o_c2), roc_auc_score(y, o_em)
        gc_ = (a_e - a_c) >= -0.01
        print(f"\n(c) dev HTS out-of-fold AUC: C2 {a_c:.3f}, EMB {a_e:.3f}, EMB - C2 {a_e - a_c:+.3f}: {'PASS' if gc_ else 'FAIL'}")
        out_["oof"] = {"c2": a_c, "emb": a_e}

        # MEDCHEM pool (filtered as in E63)
        raw = pd.read_csv(P / "e63_medchem_pool.csv")
        hts_fp = [MG_.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None]
        bmk = pd.read_csv(P / "kv7_benchmark_compounds.csv")
        ang_all = [s_ for f in FILES.values() for s_ in load_smiles(R / f)]
        guard = hts_fp + [MG_.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in list(bmk["smiles"]) + ic_ + ang_all if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None]
        med = []
        for s_ in raw["smiles"].dropna():
            m_ = standardize(s_)
            if m_ is None or not (12 <= m_.GetNumHeavyAtoms() <= 50):
                continue
            if max(DataStructs.BulkTanimotoSimilarity(MG_.GetFingerprint(m_), guard)) >= 0.50:
                continue
            med.append(Chem.MolToSmiles(m_))
        med = list(dict.fromkeys(med))
        print(f"\nMEDCHEM pool {len(med)} after the E63 filter; scoring it (embeddings are cached after the first pass)")
        S_med = logits_for(med)

        # (e1): style preference
        rs_ = np.random.default_rng(SEED + 11)
        mi, li = rs_.choice(len(med), min(5000, len(med)), replace=False), rs_.choice(len(pool), 5000, replace=False)
        sty = {}
        for k in ("EMB", "C2"):
            sty[k] = float(roc_auc_score(np.r_[np.ones(len(mi)), np.zeros(len(li))], np.r_[S_med[k][mi], S_mls[k][li]]))
        e1 = sty["EMB"] <= 0.60 and (sty["EMB"] - sty["C2"]) <= 0.10
        print(f"(e1) style preference, AUC of the model score for MEDCHEM vs MLSMR compounds (0.5 = none): EMB {sty['EMB']:.3f}, C2 {sty['C2']:.3f}: {'PASS' if e1 else 'FAIL (style channel suspected)'}")
        out_["style_auc"] = sty

        # (e2): Icagen vs MEDCHEM decoys, M2
        med_props, med_b = props(med), b0s(med)
        own_m, _ = build_decoys_m2(ic_, med_props, med_b, b0s(ic_), a.per_pos)
        r_m = summ("Icagen vs MEDCHEM decoys", shares3(ic_, own_m, logits_for(ic_), S_med, med_b), lab_, np.arange(len(ic_)))
        e2 = r_m["EMB-C2"] >= 0.03 and r_m["EMB-C2_ci"][0] > 0
        print(f"(e2) EMB - C2 >= +0.03 with lower bound > 0 against MEDCHEM decoys: {'PASS' if e2 else 'FAIL'}   (robustness check; matching imperfect, E63b)")
        out_["icagen_medchem"] = r_m

        print(f"\nGates: (a) {'PASS' if ga else 'FAIL'}; (b) {'PASS' if gb else 'FAIL'}; (c) {'PASS' if gc_ else 'FAIL'}; (e1) {'PASS' if e1 else 'FAIL'}; (e2) {'PASS' if e2 else 'FAIL'}")
        allp = ga and gb and gc_ and e1 and e2
        if not allp:
            v = "REJECTED: plain C2 stays (gates not all passed; Angelini NOT used)" if match_ok else "NO VERDICT (matching inadequate); Angelini NOT used"
        elif a.quick:
            v = "quick run: confirmation skipped"
        elif marker.exists():
            v = f"{marker.name} exists: the single Angelini confirmation of EMB alone was already run; not repeated"
        else:
            print("\n== CONFIRMATION (once): EMB alone on Angelini S2, S3, S5a, S5b ==")
            pos, setof, labels, off = [], [], [], 0
            for n_, f in FILES.items():
                lst = load_smiles(R / f)
                if lst:
                    lb, _ = butina(lst)
                    pos += lst
                    setof += [n_] * len(lst)
                    labels += list(lb + off)
                    off += int(lb.max()) + 1
            setof, labels = np.array(setof), np.array(labels)
            own2, _ = build_decoys(pos, pool, pm, a.per_pos)
            per2 = shares3(pos, own2, logits_for(pos), S_mls, b_pool)
            ok_idx = []
            for n_ in FILES:
                ix_ = np.where(setof == n_)[0]
                if len(ix_):
                    b_ = float(per2["B0"][ix_].mean())
                    print(f"   {n_}: n {len(ix_)}  C2 {cw_mean(per2['C2'], labels, ix_):.3f}  EMB {cw_mean(per2['EMB'], labels, ix_):.3f}  BAG8 {cw_mean(per2['BAG8'], labels, ix_):.3f}  B0 plain {b_:.3f} " + ("ok" if b_ <= 0.58 else "FAILED matching; excluded"))
                    if b_ <= 0.58:
                        ok_idx += list(ix_)
            if ok_idx:
                ix = np.array(ok_idx)
                d1, d2 = cw_mean(per2["EMB"] - per2["C2"], labels, ix), cw_mean(per2["EMB"] - per2["BAG8"], labels, ix)
                print(f"POOLED (matching ok, {len(ix)} positives): EMB - C2 {d1:+.3f}, EMB - BAG8 {d2:+.3f}")
                out_["angelini"] = {"emb_minus_c2": d1, "emb_minus_bag8": d2, "n": int(len(ix))}
                v = "ACCEPTED as a computational result (all gates and the confirmation passed); nothing adopted automatically" if (d1 > 0 and d2 > 0) else "REJECTED: the confirmation contradicts (d); plain C2 stays"
            else:
                v = "NO VERDICT on (d): no Angelini set passed matching; EMB alone NOT accepted, plain C2 stays"
            marker.write_text(json.dumps({"done": True}))
        print(f"\n== PRE-DECLARED READING (E69b) == {v}")
        out_["verdict"] = v
        (R / "pretrained_views_followup.json").write_text(json.dumps(out_, indent=2, default=float))

    if a.followup:
        return followup()

    # ---------------- Icagen ----------------
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    lab_ic, _ = butina(ic)
    print("\n== DEVELOPMENT: Icagen ==")
    own, k_ = build_decoys(ic, pool, pm, a.per_pos)
    per = per_pos(ic, own, ens(z(single_logits(ic, "icagen"))))
    res = summarize("Icagen", per, lab_ic, np.arange(len(ic)))
    match_ok = res["b0_plain"] <= 0.58
    print(f"Matching check: B0 plain {res['b0_plain']:.3f} (<= 0.58): {'ok' if match_ok else 'FAILED, no verdict'}")

    # ---------------- gate (c) ----------------
    print("\n== gate (c): dev HTS check ==")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    folds = list(GroupKFold(5).split(X, y, groups))
    oof_c2 = np.zeros(len(y))
    oof_emb = np.zeros(len(y))
    for tr, te in folds:
        oof_c2[te] = logit(fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1])
        if "EMB" in cands:
            oof_emb[te] = logit(fit(E_dev[tr], y[tr], par).predict_proba(E_dev[te])[:, 1])
    zz = lambda v, ref: (v - ref.mean()) / (ref.std() + 1e-9)
    gc = {}
    if "EMB" in cands:
        ens_o = (zz(oof_c2, oof_c2) + zz(oof_emb, oof_emb)) / 2
        a_c, a_e = roc_auc_score(y, oof_c2), roc_auc_score(y, ens_o)
        gc["EMB"] = (a_e - a_c) >= -0.01
        print(f"EMB 5-fold OOF AUC: C2 {a_c:.3f}, EN_EMB {a_e:.3f}, diff {a_e - a_c:+.3f}: {'PASS' if gc['EMB'] else 'FAIL'}")
    tr0, te0 = folds[0]
    for k, g in gnn.items():
        gs = np.r_[tr0[y[tr0] == 1], np.random.default_rng(SEED + 6).choice(tr0[y[tr0] == 0], min(n_neg, int((y[tr0] == 0).sum())), replace=False)]
        try:
            g0 = Gnn(k, k == "GF", workdir, epochs, a.workers)
            g0.train(list(dev["smiles_std"].iloc[gs]), y[gs], f"{k}_fold0")
            lg = g0.predict(list(dev["smiles_std"].iloc[te0]), f"{k}_fold0_test")
            ens_o = (zz(oof_c2[te0], oof_c2[te0]) + zz(lg, lg)) / 2
            a_c, a_e = roc_auc_score(y[te0], oof_c2[te0]), roc_auc_score(y[te0], ens_o)
            gc[k] = (a_e - a_c) >= -0.01
            print(f"{k} fold-0 AUC ({int(y[te0].sum())} positives): C2 {a_c:.3f}, EN_{k} {a_e:.3f}, diff {a_e - a_c:+.3f}: {'PASS' if gc[k] else 'FAIL'}")
        except Exception as e:
            gc[k] = False
            print(f"{k}: fold-0 check FAILED to run ({e}); the candidate cannot pass gate (c)")

    out = {"icagen": res, "gate_c": gc, "candidates": cands}
    passed = []
    print("\n== GATES ==")
    for k in cands:
        e = f"EN_{k}"
        ga = match_ok and res[e + "-C2"] >= 0.03 and res[e + "-C2_lb"] > 0
        gb = match_ok and res[e + "-CTRL2"] >= 0.02 and res[e + "-CTRL2_lb"] > 0
        print(f"{e}: (a) {'PASS' if ga else 'FAIL'}; (b) {'PASS' if gb else 'FAIL'}; (c) {'PASS' if gc.get(k) else 'FAIL'}")
        if ga and gb and gc.get(k):
            passed.append(k)
    out["passed_abc"] = passed
    verdicts = {k: ("NO VERDICT (matching inadequate)" if not match_ok else "REJECTED: plain C2 stays (gates a-c not all passed; Angelini NOT used)") for k in cands}

    def finish():
        print("\n== PRE-DECLARED READINGS ==")
        for k, v in verdicts.items():
            print(f"EN_{k}: {v}")
        out["verdicts"] = verdicts
        (R / "pretrained_views_eval.json").write_text(json.dumps(out, indent=2, default=float))

    if not passed or a.quick:
        if passed and a.quick:
            print("--quick: confirmation skipped.")
        return finish()

    pos, setof, labels, off = [], [], [], 0
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        if lst:
            lb, _ = butina(lst)
            pos += lst
            setof += [n_] * len(lst)
            labels += list(lb + off)
            off += int(lb.max()) + 1
    setof, labels = np.array(setof), np.array(labels)
    own2, _ = build_decoys(pos, pool, pm, a.per_pos)
    per2 = per_pos(pos, own2, ens(z(single_logits(pos, "angelini"))))
    for k in passed:
        marker = R / f"e69_{k}_confirmation_done.json"
        e = f"EN_{k}"
        if marker.exists():
            verdicts[k] = f"{marker.name} exists: the single Angelini confirmation for {k} was already run; not repeated"
            continue
        print(f"\n== CONFIRMATION (once) for {e}: Angelini S2, S3, S5a, S5b ==")
        ok_idx = []
        for n_ in FILES:
            idx = np.where(setof == n_)[0]
            if len(idx) and float(per2["B0"][idx].mean()) <= 0.58:
                ok_idx += list(idx)
            elif len(idx):
                print(f"   {n_}: matching check FAILED (B0 plain {per2['B0'][idx].mean():.3f}); excluded from the pooled gate (d)")
        if ok_idx:
            ix = np.array(ok_idx)
            d1, d2 = cw_mean(per2[e] - per2["C2"], labels, ix), cw_mean(per2[e] - per2["CTRL2"], labels, ix)
            print(f"POOLED (matching ok, {len(ix)} positives): {e} - C2 {d1:+.3f}, {e} - CTRL2 {d2:+.3f}")
            verdicts[k] = "ACCEPTED as a computational result (all gates a-d passed); Angelini chemistry only; nothing adopted automatically" if (d1 > 0 and d2 > 0) else "REJECTED: the confirmation contradicts (d); plain C2 stays"
            out[f"angelini_{k}"] = {"vs_C2": d1, "vs_CTRL2": d2, "n": int(len(ix))}
        else:
            verdicts[k] = "NO VERDICT on (d): no Angelini set passed matching; not accepted, plain C2 stays"
        marker.write_text(json.dumps({"done": True}))
    finish()


if __name__ == "__main__":
    main()
