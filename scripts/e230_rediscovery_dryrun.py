#!/usr/bin/env python
"""
E230 (declared in docs/experiment_log.md BEFORE it is run): REDISCOVERY DRY RUN. Can the FROZEN production W/C rankings pull held-out, literature-reported Kv7.2 openers out of a pool of property-matched vendor decoys? A RETROSPECTIVE, no-lab stand-in for the E229 readout. Production untouched; no gate moves; C stays NOT CONFIRMED; nothing here is ever logged as a prospective hit.
Question: with the models frozen (models\\c_production_v2.joblib, models\\w_production_v3.joblib), do compounds that were in NO training pool and that a paper or patent reports as potent openers (EC50 <= 10 uM, the E219/E229 hit threshold) rank above matched decoys that are ASSUMED inactive?
Commands (each refuses to overwrite its output):
  template   python scripts\\e230_rediscovery_dryrun.py template
             writes reports\\e230_heldout_actives_TEMPLATE.csv (columns: source, compound_id, smiles, ec50_uM, assay, note). Fill it (extraction of patents/papers NOT yet in any pool) and save as reports\\e230_heldout_actives.csv.
  build      python scripts\\e230_rediscovery_dryrun.py build [--decoys-per-active 50] [--decoys-csv CATALOGUE.csv --decoy-smiles-col smiles]
             1 standardise actives; drop any active whose flat InChIKey is in the training pool (it is not held out) and list them; keep only EC50 <= 10 uM as hit-equivalents (others are listed, not used);
             2 decoys: from reports\\phase3_table_newC2.csv (eligible = n_flags 0) OR from --decoys-csv, matched to each active on heavy atoms (+/- 2) and Crippen logP (+/- 0.5), chosen at random among matches (seed 230), no decoy reused, never an exact pool member;
             3 writes reports\\e230_pool_to_score.csv (pool_id, smiles) and PRIVATE reports\\e230_pool_master.csv (labels). Warns if an active has < 10 matching decoys.
  score      python scripts\\e230_rediscovery_dryrun.py score [--workers 8]
             FROZEN SCORER (a standalone copy of prod_feat in e212_retrain_pool.py: same features, same stored models, same stored reference percentiles; nothing is refitted). First a VALIDATION GATE: 300 compounds of reports\\phase3_table_newC2.csv are rescored and must reproduce its pctW and pctC (Spearman >= 0.98 for both and median |difference| <= 0.02); if not, the script stops and prints 'SCORER DOES NOT REPRODUCE PRODUCTION: do not use'. Then the pool is scored; writes reports\\e230_pool_scored.csv.
  readout    python scripts\\e230_rediscovery_dryrun.py readout --tag TAG
             applies the DECLARED readings below; writes reports\\e230_readout_<tag>.json and reports\\e230_hits_<tag>.csv (the held-out actives with their pool ranks).
DECLARED RULES
 Pool score = the shortlist rule of E212/E229: rank_best = min(rank_W, rank_C), ranks computed WITHIN the pool (1 = best). Primary statistic = AUC of -rank_best, actives vs decoys, with a bootstrap (5,000 draws, actives and decoys resampled separately) 95 % interval. W alone and C alone are descriptive. Baselines (descriptive): Crippen logP and heavy atoms (they should be near 0.5 because of the matching; if logP AUC is outside 0.40-0.60 the matching is declared inadequate and the readout is flagged).
 READING 1: REDISCOVERY SUPPORTED if AUC >= 0.70 and the lower bound > 0.60; WEAK if the lower bound > 0.50 but not SUPPORTED; NOT DEMONSTRATED otherwise (never read as 'the model does not work': decoys are assumed inactive, so the true AUC can only be higher than measured by the decoy noise, and the actives are few).
 READING 2 (top-N, the E229 model-arm size): N = 40 compounds of the pool with the best rank_best; number of held-out actives among them, Wilson 95 %; one-sided hypergeometric p against the pool base rate; ENRICHED if p <= 0.10 (same alpha as E219/E220). Also the hits in the top 1 %, 5 %, 10 % of the pool and the enrichment factor at each.
 READING 3 (novelty, descriptive but declared): actives split by max Tanimoto (Morgan r2, 2,048 bits) to the production pool positives: NEAR >= 0.50, FAR < 0.50; AUC for each stratum against all decoys. A SUPPORTED result that holds only for NEAR actives is reported as 'rediscovery of near neighbours, not transfer to new chemotypes'.
 READING 4 (LE-qualified, as E220): actives with LE = 1.37 x (6 - log10 EC50 uM) / HA >= 0.30, reported separately (hits in top 40, AUC).
 Per-source breakdown (descriptive): AUC and hits in the top 5 % for each source in the actives file.
PREDICTIONS (mine, blind, before any score exists): (1) the validation gate passes (75 %); (2) READING 1: SUPPORTED 45 %, WEAK 35 %, NOT DEMONSTRATED 20 %; (3) AUC of the NEAR stratum exceeds the FAR stratum by >= 0.10 (65 %); (4) READING 2 ENRICHED (55 %); (5) logP baseline AUC within 0.40-0.60 (85 %); (6) at least one source with AUC < 0.60 (60 %).
CAVEATS: (a) decoys are ASSUMED inactive (unlabelled vendor compounds, a few may be real openers); (b) when decoys come from phase3_table_newC2.csv they are the TOP of an earlier C2 ranking of a larger catalogue, so they are model-favoured: this makes the test harder, not easier (use --decoys-csv with a random catalogue sample for an unbiased pool; run both, declared); (c) held-out actives are known compounds from medicinal-chemistry papers and patents, typically optimised series: far easier to recognise than random new chemistry, so this does NOT measure the hit rate on a vendor library; (d) extraction is by hand from patents and papers (structures from drawings): errors possible, flagged per row in 'note'; (e) heavy-atom/logP matching does not match shape or scaffold, so the models may separate drug-like optimised compounds from catalogue compounds without any Kv7.2 knowledge: a possible source of optimism (decoys of a different 'style'); style-matching is NOT done here and is declared as the largest threat to validity; (f) n actives may be tens: wide intervals.
ADDENDUM A (declared 2026-11-25, BEFORE any real build/score/readout; it adds readings, it changes none of READINGS 1-4, the predictions above or any threshold):
 R5 SIMILARITY BASELINE: AUC of maxsim_lit (maximum Tanimoto, Morgan r2 2,048 bits, to the production-pool positives; a parameter-free nearest-neighbour score, the memorisation baseline of the LIT-PCBA audit) and of maxsim_HTS, on the same pool. Paired bootstrap (5,000 draws, same resampled compounds) of AUC(rank_best) - AUC(maxsim_lit): BEYOND SIMILARITY if the lower bound > 0, WORSE THAN SIMILARITY if the upper bound < 0, else NOT SEPARABLE FROM SIMILARITY. The same difference is reported inside the FAR stratum. Top-40 hits of the baseline are reported next to the pipeline's. If the verdict is not BEYOND SIMILARITY, R1 is read as 'resemblance to the training positives', not as evidence of new knowledge.
 R6 E208 KNOWN INACTIVES (descriptive): the 12 E208 'inactives' (+/- in Table 2) HELD OUT of the E212 retrain (reports\\e212_heldout_negatives.csv, split = held_out; never trained on by W or C) are added to the scored pool as role inactive_E208. They are NOT part of the primary decoys, and the primary ranks are computed on actives + decoys only; each inactive receives the rank it would have had inserted into that ranking. Reported: how many of the 12 fall in the top 40 and in the top 5 % (rank_best), share with pctW and pctC >= 0.90, AUC of the held-out actives against these 12 (bootstrap), and READING: KNOWN INACTIVES RANKED AS HITS if at least 6 of 12 are in the top 5 %, else KNOWN INACTIVES NOT FAVOURED. The 23 E208 inactives that W was trained on are NOT used (in-sample).
 Predictions for the addendum (blind): (7) R5 verdict BEYOND SIMILARITY 30 %, NOT SEPARABLE 50 %, WORSE 20 %; (8) AUC(maxsim_lit) within 0.10 of AUC(rank_best) (60 %); (9) R6 KNOWN INACTIVES RANKED AS HITS (75 %: E211/E212 put them at percentile 1.000, the models recognise the family); (10) AUC of the actives against the 12 inactives <= 0.60 (65 %).
 Caveats of R6: all 12 inactives are one family (benzimidazole amides) that is in the pool; the held-out actives are of other families, so this arm tests the false-positive behaviour of the family recognition, not a within-family contrast (that is E213: A vs I 0.47). n = 12: wide intervals.
ADDENDUM B (declared 2026-11-25, BEFORE any real run of the variant; a SEPARATE, WEAKER test that never replaces or relaxes the numeric E230 and changes none of its thresholds): VARIANT FOR BINNED PATENTS (--variant binned on every command; files carry the prefix e230b_ instead of e230_). Why: several held patents (Humanwell WO2025198930: fold increase in current at 1 uM in bins -, +, ++, +++; Xenon: category bins) give NO numeric EC50, so they cannot enter the numeric test.
 Input: reports\\e230b_binned_actives.csv (template via 'template --variant binned'): source, compound_id, smiles, bin (as printed), bin_rank (integer, higher = more active, assigned from the patent's own legend), conc_uM (the one tested concentration), assay, note. Compounds already in the pool are dropped and listed, as in the numeric test.
 Roles: per source, compounds in the TOP bin = active (hit-equivalent: the strongest class the patent reports, NOT the numeric 10 uM rule); compounds in the LOWEST bin (when it is below the top) = measured-weak, role inactive_binned (outside the primary decoys, inserted into the primary ranking like the E208 inactives); intermediate bins are listed and not used. Bins differ between patents, so they are never mixed inside one source. Decoys, matching, scorer, validation gate and READINGS 1-3, 5 are as in the numeric test. READING 4 (LE) does not exist (no EC50).
 READING 1B (replaces R1 for this variant): REDISCOVERY SUPPORTED (BINNED) only if pooled AUC >= 0.70, bootstrap lower bound > 0.60 AND at least two thirds of the sources (with >= 5 top-bin actives) have their own AUC >= 0.60; otherwise WEAK if the pooled lower bound > 0.50, else NOT DEMONSTRATED. READING 7 (descriptive, in-family): number of the measured-weak compounds in the top 5 % of the primary ranking and the AUC of the top-bin actives against them, per source: the true analogue of A vs I inside a patent (E213 found 0.47 for W/C); KNOWN WEAK COMPOUNDS RANKED AS HITS if at least half are in the top 5 %, else NOT FAVOURED.
 Predictions for B (blind): (11) READING 1B SUPPORTED 35 % / WEAK 35 % / NOT DEMONSTRATED 30 %; (12) R5 BEYOND SIMILARITY 25 %; (13) READING 7 at least half of the measured-weak compounds in the top 5 %: 65 % (they sit in the same chemotype as the actives); (14) AUC top-bin vs measured-weak within a source between 0.40 and 0.60 for the production rank (70 %).
 Caveats of B: the top bin is a coarse class (a few percent of compounds can be borderline), one concentration only, bins are patent-specific (no pooled potency), top bins may include assay noise, structures come from drawings or names (extraction error), no LE. A SUPPORTED reading here is weaker evidence than the numeric one and is reported as such.
Usage order: template -> (fill and save e230_heldout_actives.csv) -> build -> score -> readout. Needs reports\\phase3_table_newC2.csv, models\\c_production_v2.joblib, models\\w_production_v3.joblib, data\\processed\\hts_split.csv, hts_features_dev.npz, the E69 GF model folder (reports\\e69_work\\GF_full_model) and reports\\e103_gf_cache.pkl.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import hypergeom, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")
SEED = 230
PFX = "e230"
VARIANT = "numeric"
ALPHA = 0.10
TOPN = 40
EC_HIT = 10.0
LE_MIN = 0.30


def dirs():
    from common import DIRS, ensure_directories
    ensure_directories()
    return DIRS["reports"], DIRS["processed"]


def std(smi):
    from chem_utils import standardize
    if not isinstance(smi, str):
        return None
    m = standardize(smi)
    return Chem.MolToSmiles(m) if m is not None else None


def flat_key(smi):
    m = Chem.MolFromSmiles(smi)
    return MolToInchiKey(m).split("-")[0] if m is not None else None


def props(smi):
    m = Chem.MolFromSmiles(smi)
    return m.GetNumHeavyAtoms(), Crippen.MolLogP(m)


def wilson(h, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = h / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - w), float(c + w))


def auc(score, y):
    y = np.asarray(y)
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def boot_auc(score, y, rng, n=5000):
    score, y = np.asarray(score, float), np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = []
    for _ in range(n):
        b = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        out.append(roc_auc_score(y[b], score[b]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ---------------------------------------------------------------- template / build
def cmd_template(a, R):
    if VARIANT == "binned":
        p = R / "e230b_binned_actives_TEMPLATE.csv"
        if p.exists():
            raise SystemExit(f"{p.name} exists")
        pd.DataFrame(columns=["source", "compound_id", "smiles", "bin", "bin_rank", "conc_uM", "assay", "note"]).to_csv(p, index=False)
        print(f"wrote {p}. Fill: one row per example compound of a BINNED patent with its printed bin, an integer bin_rank from the patent's legend (higher = more active), the tested concentration in uM. Save as reports\\e230b_binned_actives.csv. Include ALL compounds of the table (top and lowest bin are both used).")
        return
    p = R / "e230_heldout_actives_TEMPLATE.csv"
    if p.exists():
        raise SystemExit(f"{p.name} exists")
    pd.DataFrame(columns=["source", "compound_id", "smiles", "ec50_uM", "assay", "note"]).to_csv(p, index=False)
    print(f"wrote {p}. Fill: one row per compound with a NUMERIC EC50 in uM (patent example tables, paper tables); source = e.g. XENON_WO..., assay = e.g. 'HEK293 KCNQ2 Tl flux'; note = transcription doubts. Save as reports\\e230_heldout_actives.csv.")


def load_pool_keys():
    import joblib
    R, _ = dirs()
    j = joblib.load(R.parent / "models" / "c_production_v2.joblib")
    pool = list(j["pool"])
    keys = {flat_key(s) for s in pool}
    return j, pool, keys


def cmd_build(a, R):
    outs = [R / f"{PFX}_pool_to_score.csv", R / f"{PFX}_pool_master.csv"]
    if any(o.exists() for o in outs):
        raise SystemExit(f"{PFX}_pool_* exists: build already ran (delete deliberately and log the reason)")
    ap_ = R / ("e230b_binned_actives.csv" if VARIANT == "binned" else "e230_heldout_actives.csv")
    if not ap_.exists():
        raise SystemExit(f"{ap_} does not exist yet. 'build' needs the held-out actives file: run 'template', fill reports\\e230_heldout_actives_TEMPLATE.csv (one row per compound with a numeric EC50 in uM from a paper or patent that is in no training pool) and save it as reports\\e230_heldout_actives.csv")
    act = pd.read_csv(ap_, dtype=str, keep_default_na=False)
    act["smi"] = [std(s) for s in act["smiles"]]
    binned = VARIANT == "binned"
    if binned:
        act["ec50"] = np.nan
        act["rk"] = pd.to_numeric(act["bin_rank"], errors="coerce")
        bad = act[act["smi"].isna() | act["rk"].isna()]
    else:
        act["ec50"] = pd.to_numeric(act["ec50_uM"], errors="coerce")
        bad = act[act["smi"].isna() | act["ec50"].isna()]
    for _, r in bad.iterrows():
        print(f"   dropped (bad SMILES or non-numeric {'bin_rank' if binned else 'EC50'}): {r['source']} {r['compound_id']}")
    act = act.drop(bad.index)
    j, pool, pkeys = load_pool_keys()
    act["key"] = [flat_key(s) for s in act["smi"]]
    inpool = act[act["key"].isin(pkeys)]
    for _, r in inpool.iterrows():
        print(f"   NOT HELD OUT (flat structure is in the training pool): {r['source']} {r['compound_id']}")
    act = act[~act["key"].isin(pkeys)].drop_duplicates("key")
    weaklow = act.iloc[0:0]
    if binned:
        topr = act.groupby("source")["rk"].transform("max")
        lowr = act.groupby("source")["rk"].transform("min")
        weaklow = act[(act["rk"] == lowr) & (lowr < topr)].reset_index(drop=True)
        nmid = int(((act["rk"] < topr) & (act["rk"] > lowr)).sum())
        act = act[act["rk"] == topr].reset_index(drop=True)
        print(f"BINNED variant: {len(act)} top-bin actives, {len(weaklow)} lowest-bin measured-weak compounds (role inactive_binned), {nmid} intermediate-bin compounds listed and not used, after dropping {len(inpool)} pool members")
        for sname, g in act.groupby("source"):
            print(f"   source {sname}: {len(g)} top-bin actives" + ("  (< 5: excluded from the per-source rule of READING 1B)" if len(g) < 5 else ""))
    else:
        weak = act[act["ec50"] > EC_HIT]
        act = act[act["ec50"] <= EC_HIT].reset_index(drop=True)
        print(f"actives: {len(act)} hit-equivalents (EC50 <= {EC_HIT} uM) after dropping {len(inpool)} pool members and {len(weak)} weaker compounds (listed, not used)")
    if len(act) < 10:
        print("WARNING: fewer than 10 held-out actives: any reading will be very wide")
    if a.decoys_csv:
        d = pd.read_csv(a.decoys_csv, dtype=str, keep_default_na=False)
        dsm = [std(s) for s in d[a.decoy_smiles_col]]
        dec = pd.DataFrame(dict(smi=[s for s in dsm if s]))
        dsrc = f"decoys-csv {a.decoys_csv}"
    else:
        vt = pd.read_csv(R / "phase3_table_newC2.csv")
        nf = pd.to_numeric(vt["n_flags"], errors="coerce").fillna(99) if "n_flags" in vt.columns else pd.Series(0, index=vt.index)
        dec = pd.DataFrame(dict(smi=[s for s in (std(x) for x in vt.loc[nf == 0, "smiles"]) if s]))
        dsrc = "phase3_table_newC2.csv (eligible, TOP of an earlier C2 ranking: model-favoured, see caveat b)"
    dec["key"] = [flat_key(s) for s in dec["smi"]]
    dec = dec[~dec["key"].isin(pkeys) & ~dec["key"].isin(set(act["key"]))].drop_duplicates("key").reset_index(drop=True)
    pr = np.array([props(s) for s in dec["smi"]])
    dec["HA"], dec["logP"] = pr[:, 0], pr[:, 1]
    rng = np.random.default_rng(SEED)
    used, rows, short = set(), [], 0
    for i, r in act.iterrows():
        ha, lp = props(r["smi"])
        ok = np.where((np.abs(dec["HA"] - ha) <= 2) & (np.abs(dec["logP"] - lp) <= 0.5))[0]
        ok = [k for k in ok if k not in used]
        pick = list(rng.choice(ok, min(a.decoys_per_active, len(ok)), replace=False)) if ok else []
        if len(pick) < 10:
            short += 1
            print(f"   WARNING: active {r['source']} {r['compound_id']} (HA {ha}, logP {lp:.2f}) has only {len(pick)} matching decoys")
        used.update(pick)
        rows += [("decoy", dec.loc[k, "smi"], "", "", int(i)) for k in pick]
    master = [("active", r["smi"], r["source"], r["compound_id"], r["ec50"]) for _, r in act.iterrows()] + [(k, s, so, cid, e) for k, s, so, cid, e in rows]
    for _, r in weaklow.iterrows():
        master.append(("inactive_binned", r["smi"], r["source"], r["compound_id"], ""))
    ip = R / "e212_heldout_negatives.csv"
    if ip.exists():
        ni = pd.read_csv(ip, dtype=str, keep_default_na=False)
        ni = ni[ni["split"] == "held_out"]
        for sm in ni["smiles"]:
            s2 = std(sm)
            if s2 and flat_key(s2) not in pkeys:
                master.append(("inactive_E208", s2, "E208_US12351559", "held_out_inactive", ""))
        print(f"E208 held-out inactives added as role inactive_E208: {sum(1 for x in master if x[0] == 'inactive_E208')} (declared: 12)")
    else:
        print("NOTE: reports\\e212_heldout_negatives.csv not found: R6 (E208 inactives) will be skipped")
    m = pd.DataFrame(master, columns=["role", "smiles", "source", "compound_id", "ec50_uM"])
    m = m.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    m.insert(0, "pool_id", [f"P{k + 1:05d}" for k in range(len(m))])
    m["HA"], m["logP"] = zip(*[props(s) for s in m["smiles"]])
    m["LE"] = np.where(m["role"] == "active", 1.37 * (6 - np.log10(pd.to_numeric(m["ec50_uM"], errors="coerce").clip(lower=1e-6))) / m["HA"], np.nan)
    m[["pool_id", "smiles"]].to_csv(outs[0], index=False)
    m.to_csv(outs[1], index=False)
    print(f"decoy source: {dsrc}")
    print(f"pool: {len(m)} compounds = {len(act)} actives + {int((m['role'] == 'decoy').sum())} decoys + {int((m['role'] == 'inactive_E208').sum())} E208 inactives + {int((m['role'] == 'inactive_binned').sum())} measured-weak (binned); actives with < 10 decoys: {short}")
    ac, dc = m[m["role"] == "active"], m[m["role"] == "decoy"]
    print(f"roles: {m['role'].value_counts().to_dict()}")
    print(f"matching check: HA mean active {ac['HA'].mean():.1f} vs decoy {dc['HA'].mean():.1f}; logP mean active {ac['logP'].mean():.2f} vs decoy {dc['logP'].mean():.2f}")
    print(f"wrote reports\\{PFX}_pool_to_score.csv and PRIVATE reports\\{PFX}_pool_master.csv")


# ---------------------------------------------------------------- frozen scorer
class Frozen:
    """Standalone copy of prod_feat (e212_retrain_pool.py). Everything comes from the stored joblib or is recomputed deterministically; nothing is refitted."""

    def __init__(self, workers):
        import joblib
        from icagen_eval import MG
        from gf_followup_eval import GF
        from transfer_chembl_test import dev_features, matrix
        from train_hts_models import compute_features
        R, P = dirs()
        self.MG, self.matrix, self.cf, self.workers = MG, matrix, compute_features, workers
        j = joblib.load(R.parent / "models" / "c_production_v2.joblib")
        self.j = j
        sp = pd.read_csv(P / "hts_split.csv")
        dev = sp[sp["split"] == "dev"].reset_index(drop=True)
        counts, _ = dev_features(dev, workers)
        self.keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
        self.pfp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in j["pool"]]
        self.dpos = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in j["dpos_smiles"]]
        self.gf = GF(R, workers)
        self.gs = np.asarray(j["g_sorted"])

    @staticmethod
    def pct_of(ref, v):
        return (np.searchsorted(ref, v, "left") + np.searchsorted(ref, v, "right")) / (2.0 * len(ref))

    def pctg(self, v):
        return self.pct_of(self.gs, v)

    @staticmethod
    def lg(p):
        p = np.clip(p, 0.005, 0.995)
        return np.log(p / (1 - p))

    @staticmethod
    def lgit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def member_logits(self, ms, Xm):
        from chembl_variant_eval import addcol
        Z = addcol(Xm, np.zeros(Xm.shape[0]))
        return np.vstack([self.lgit(m.predict_proba(Z)[:, 1]) for m in ms])

    def score(self, smiles):
        j = self.j
        cc, dd = self.cf(list(smiles), self.workers)
        Xn = self.matrix(cc, dd, self.keep)
        Ln = self.member_logits(j["prod"], Xn)
        lw = Ln.mean(axis=0)
        pw = self.pct_of(j["w_srt"], lw)
        lwB = self.member_logits(j["prodB"], Xn).mean(axis=0)
        pwB = self.pct_of(j["wB_srt"], lwB)
        if j["u_bag"]:
            u = np.std([self.pct_of(j["mem_srts"][i], Ln[i]) for i in range(Ln.shape[0])], axis=0)
        else:
            Lsn = self.member_logits(j["subs"], Xn)
            u = np.std([self.pct_of(j["mem_srts"][i], Lsn[i]) for i in range(Lsn.shape[0])], axis=0)
        g_raw = np.asarray(self.gf(list(smiles)), float)
        pg = np.where(np.isfinite(g_raw), self.pctg(g_raw), 0.5)
        fps = [self.MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
        mh = np.array([max(DataStructs.BulkTanimotoSimilarity(f, self.dpos)) for f in fps])
        ml = np.array([max(DataStructs.BulkTanimotoSimilarity(f, self.pfp)) for f in fps])
        lwq, lgf = self.lg(pw), self.lg(pg)
        F = np.c_[lwq, lgf, mh, ml, u, lwq * ml, lgf * (mh - ml)]
        cm = j["meta"].decision_function(j["sc_m"].transform(F))
        return pd.DataFrame(dict(pctW=pwB, pctC=self.pct_of(j["c_srt"], cm), pctGF=pg, maxsim_HTS=mh, maxsim_lit=ml, u_W=u, logitW=lwB, C_raw=cm))


def cmd_score(a, R):
    out = R / f"{PFX}_pool_scored.csv"
    if out.exists():
        raise SystemExit(f"{PFX}_pool_scored.csv exists")
    fz = Frozen(a.workers)
    # validation gate
    vt = pd.read_csv(R / "phase3_table_newC2.csv")
    vt["s"] = [std(s) for s in vt["smiles"]]
    vt = vt[vt["s"].notna() & vt["pctW"].notna() & vt["pctC"].notna()]
    samp = vt.sample(min(300, len(vt)), random_state=SEED)
    sc = fz.score(list(samp["s"]))
    rw = spearmanr(sc["pctW"], samp["pctW"])[0]
    rc = spearmanr(sc["pctC"], samp["pctC"])[0]
    dw = float(np.median(np.abs(sc["pctW"].to_numpy() - samp["pctW"].to_numpy())))
    dc = float(np.median(np.abs(sc["pctC"].to_numpy() - samp["pctC"].to_numpy())))
    print(f"VALIDATION GATE on {len(samp)} vendor-table compounds: Spearman W {rw:.4f}, C {rc:.4f}; median |diff| W {dw:.4f}, C {dc:.4f}")
    if not (rw >= 0.98 and rc >= 0.98 and dw <= 0.02 and dc <= 0.02):
        raise SystemExit("SCORER DOES NOT REPRODUCE PRODUCTION: do not use these scores (report the numbers above; do not edit the gate)")
    print("gate passed: the standalone scorer reproduces the production vendor table")
    pool = pd.read_csv(R / f"{PFX}_pool_to_score.csv")
    s = fz.score(list(pool["smiles"]))
    res = pd.concat([pool.reset_index(drop=True), s], axis=1)
    res["rank_W"] = res["pctW"].rank(ascending=False, method="first")
    res["rank_C"] = res["pctC"].rank(ascending=False, method="first")
    res["rank_best"] = res[["rank_W", "rank_C"]].min(axis=1)
    res.to_csv(out, index=False)
    print(f"wrote {out.name} ({len(res)} compounds)")


# ---------------------------------------------------------------- readout
def cmd_readout(a, R):
    oj = R / f"{PFX}_readout_{a.tag}.json"
    if oj.exists():
        raise SystemExit(f"{oj.name} exists: choose another --tag")
    m = pd.read_csv(R / f"{PFX}_pool_master.csv", keep_default_na=False).merge(pd.read_csv(R / f"{PFX}_pool_scored.csv").drop(columns=["smiles"]), on="pool_id")
    allm = m.copy()
    m = m[m["role"].isin(["active", "decoy"])].reset_index(drop=True)
    inact_all = allm[allm["role"].astype(str).str.startswith("inactive_")].reset_index(drop=True)
    m["rank_W"] = m["pctW"].rank(ascending=False, method="first")
    m["rank_C"] = m["pctC"].rank(ascending=False, method="first")
    m["rank_best"] = m[["rank_W", "rank_C"]].min(axis=1)
    m["y"] = (m["role"] == "active").astype(int)
    m["LE"] = pd.to_numeric(m["LE"], errors="coerce")
    m["ec50_uM"] = pd.to_numeric(m["ec50_uM"], errors="coerce")
    rng = np.random.default_rng(SEED)
    n, na = len(m), int(m["y"].sum())
    print(f"READOUT {a.tag}: pool {n}, held-out actives {na}, decoys {n - na}")
    res = dict(tag=a.tag, n_pool=n, n_actives=na)
    sbest = -m["rank_best"].to_numpy(float)
    A = {"BEST (rank_best)": sbest, "W": m["pctW"].to_numpy(float), "C": m["pctC"].to_numpy(float), "logP baseline": m["logP"].to_numpy(float), "HA baseline": m["HA"].to_numpy(float)}
    for k, v in A.items():
        res.setdefault("auc", {})[k] = auc(v, m["y"])
    lo, hi = boot_auc(sbest, m["y"], rng)
    a0 = res["auc"]["BEST (rank_best)"]
    r1 = "REDISCOVERY SUPPORTED" if (a0 >= 0.70 and lo > 0.60) else "WEAK" if lo > 0.50 else "NOT DEMONSTRATED"
    print(f"READING 1: AUC(rank_best) {a0:.3f} (95 % {lo:.3f}-{hi:.3f}) -> {r1}; W {res['auc']['W']:.3f}, C {res['auc']['C']:.3f}; baselines logP {res['auc']['logP baseline']:.3f}, HA {res['auc']['HA baseline']:.3f}")
    flag = not (0.40 <= res["auc"]["logP baseline"] <= 0.60)
    if flag:
        print("   MATCHING FLAG: logP baseline AUC outside 0.40-0.60: matching declared inadequate; readout flagged")
    res.update(reading1=r1, auc_ci=[lo, hi], matching_flag=bool(flag))
    srt = m.sort_values("rank_best")
    top = srt.head(TOPN)
    h = int(top["y"].sum())
    pH = float(hypergeom.sf(h - 1, n, na, TOPN)) if h > 0 else 1.0
    wl, wh = wilson(h, TOPN)
    r2 = "ENRICHED" if pH <= ALPHA else "NOT ENRICHED"
    print(f"READING 2: top {TOPN} contains {h} held-out actives ({h / TOPN:.3f}, Wilson {wl:.3f}-{wh:.3f}); base rate {na / n:.4f}; one-sided hypergeometric p {pH:.4f} -> {r2}")
    res.update(reading2=dict(top_n=TOPN, hits=h, p=pH, verdict=r2, wilson=[wl, wh]))
    for fr in (0.01, 0.05, 0.10):
        k = max(1, int(round(fr * n)))
        hh = int(srt.head(k)["y"].sum())
        print(f"   top {int(fr * 100)} % ({k}): {hh}/{na} actives, enrichment factor {(hh / k) / (na / n):.2f}")
        res.setdefault("topfrac", {})[str(fr)] = dict(k=k, hits=hh, ef=(hh / k) / (na / n))
    near = m["maxsim_lit"] >= 0.50
    dec = m["y"] == 0
    strata = {}
    for nm, sel in (("NEAR (>= 0.50)", near), ("FAR (< 0.50)", ~near)):
        s_ = m[(m["y"] == 1) & sel]
        mm = pd.concat([s_, m[dec]])
        strata[nm] = dict(n=int(len(s_)), auc=auc(-mm["rank_best"], mm["y"]) if len(s_) else float("nan"))
        print(f"READING 3: {nm}: {len(s_)} actives, AUC vs all decoys {strata[nm]['auc']:.3f}")
    res["reading3"] = strata
    le = m[(m["y"] == 1) & (m["LE"] >= LE_MIN)]
    mm = pd.concat([le, m[dec]])
    a_le = auc(-mm["rank_best"], mm["y"]) if len(le) else float("nan")
    print(f"READING 4: LE-qualified actives {len(le)}: AUC {a_le:.3f}; in top {TOPN}: {int(top['pool_id'].isin(le['pool_id']).sum())}")
    res["reading4"] = dict(n=int(len(le)), auc=a_le)
    src = {}
    k5 = max(1, int(round(0.05 * n)))
    t5 = set(srt.head(k5)["pool_id"])
    for s_name, g in m[m["y"] == 1].groupby("source"):
        mm = pd.concat([g, m[dec]])
        src[s_name] = dict(n=int(len(g)), auc=auc(-mm["rank_best"], mm["y"]), top5pct=int(g["pool_id"].isin(t5).sum()))
        print(f"   source {s_name}: {len(g)} actives, AUC {src[s_name]['auc']:.3f}, in top 5 %: {src[s_name]['top5pct']}")
    res["per_source"] = src
    # ---- ADDENDUM A: R5 similarity baseline, R6 E208 known inactives ----
    def boot_diff(s1, s2, y, rg, nb=5000):
        s1, s2, y = np.asarray(s1, float), np.asarray(s2, float), np.asarray(y)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        d = []
        for _ in range(nb):
            b = np.r_[rg.choice(pos, len(pos)), rg.choice(neg, len(neg))]
            d.append(roc_auc_score(y[b], s1[b]) - roc_auc_score(y[b], s2[b]))
        return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    a_nn, a_nh = auc(m["maxsim_lit"], m["y"]), auc(m["maxsim_HTS"], m["y"]) if "maxsim_HTS" in m.columns else float("nan")
    dlo, dhi = boot_diff(sbest, m["maxsim_lit"], m["y"], rng)
    r5 = "BEYOND SIMILARITY" if dlo > 0 else "WORSE THAN SIMILARITY" if dhi < 0 else "NOT SEPARABLE FROM SIMILARITY"
    nn_top = m.sort_values("maxsim_lit", ascending=False, kind="stable").head(TOPN)
    print(f"READING 5: AUC maxsim_lit {a_nn:.3f}, maxsim_HTS {a_nh:.3f}; AUC(rank_best) - AUC(maxsim_lit) = {a0 - a_nn:+.3f} (95 % {dlo:+.3f} to {dhi:+.3f}) -> {r5}; baseline top-{TOPN} hits {int(nn_top['y'].sum())} vs pipeline {h}")
    if r5 != "BEYOND SIMILARITY":
        print("   -> R1 is read as resemblance to the training positives, not as new knowledge")
    farm = (m["y"] == 0) | (m["maxsim_lit"] < 0.50)
    if int(((m["y"] == 1) & (m["maxsim_lit"] < 0.50)).sum()) >= 3:
        mf = m[farm]
        fl, fh = boot_diff(-mf["rank_best"], mf["maxsim_lit"], mf["y"], rng)
        print(f"   FAR stratum: AUC(rank_best) {auc(-mf['rank_best'], mf['y']):.3f} vs maxsim_lit {auc(mf['maxsim_lit'], mf['y']):.3f}; difference 95 % {fl:+.3f} to {fh:+.3f}")
        res["reading5_far"] = dict(diff_ci=[fl, fh])
    res["reading5"] = dict(auc_nn_lit=a_nn, auc_nn_hts=a_nh, diff=a0 - a_nn, diff_ci=[dlo, dhi], verdict=r5, nn_top_hits=int(nn_top["y"].sum()))
    for role_, rname in (("inactive_E208", "READING 6 (E208 held-out inactives)"), ("inactive_binned", "READING 7 (measured-weak compounds of the binned patents)")):
        inact = inact_all[inact_all["role"] == role_].reset_index(drop=True)
        if not len(inact):
            print(f"{rname} skipped: none in the pool")
            continue
        for i_, r_ in inact.iterrows():
            inact.loc[i_, "rank_W"] = 1 + int((m["pctW"] > r_["pctW"]).sum())
            inact.loc[i_, "rank_C"] = 1 + int((m["pctC"] > r_["pctC"]).sum())
        inact["rank_best"] = inact[["rank_W", "rank_C"]].min(axis=1)
        ni = len(inact)
        in40 = int((inact["rank_best"] <= TOPN).sum())
        in5 = int((inact["rank_best"] <= k5).sum())
        aa = m[m["y"] == 1]
        s_act, s_in = -aa["rank_best"].to_numpy(float), -inact["rank_best"].to_numpy(float)
        yy = np.r_[np.ones(len(s_act)), np.zeros(len(s_in))]
        a6 = auc(np.r_[s_act, s_in], yy)
        l6, h6 = boot_auc(np.r_[s_act, s_in], yy, rng, 2000)
        r6 = "RANKED AS HITS" if in5 >= int(np.ceil(ni / 2)) else "NOT FAVOURED"
        print(f"{rname}: n={ni}: in top {TOPN} {in40}, in top 5 % {in5}; pctW >= 0.90: {float((inact['pctW'] >= 0.9).mean()):.2f}, pctC >= 0.90: {float((inact['pctC'] >= 0.9).mean()):.2f}; AUC top actives vs these {a6:.3f} (95 % {l6:.3f}-{h6:.3f}) -> {r6} (rule: at least half in the top 5 %)")
        res["reading6" if role_ == "inactive_E208" else "reading7"] = dict(n=ni, top40=in40, top5pct=in5, auc_act_vs_inact=a6, auc_ci=[l6, h6], verdict=r6)
        if role_ == "inactive_binned":
            for sname, g in aa.groupby("source"):
                w_ = inact[inact["source"] == sname]
                if len(w_):
                    ss = np.r_[-g["rank_best"].to_numpy(float), -w_["rank_best"].to_numpy(float)]
                    yy_ = np.r_[np.ones(len(g)), np.zeros(len(w_))]
                    print(f"   source {sname}: {len(g)} top-bin vs {len(w_)} lowest-bin: AUC {auc(ss, yy_):.3f}; lowest-bin in top 5 %: {int((w_['rank_best'] <= k5).sum())}")
        inact[["pool_id", "smiles", "pctW", "pctC", "rank_W", "rank_C", "rank_best", "maxsim_lit"]].to_csv(R / f"{PFX}_inactives_{role_}_{a.tag}.csv", index=False)
    if VARIANT == "binned":
        okp = [k for k, v in src.items() if v["n"] >= 5]
        okn = [k for k in okp if src[k]["auc"] >= 0.60]
        third = len(okp) > 0 and len(okn) >= (2 * len(okp) + 2) // 3
        r1b = "REDISCOVERY SUPPORTED (BINNED)" if (a0 >= 0.70 and lo > 0.60 and third) else "WEAK" if lo > 0.50 else "NOT DEMONSTRATED"
        print(f"READING 1B (binned): pooled AUC {a0:.3f} (lower {lo:.3f}); sources with >= 5 top-bin actives {len(okp)}, of which AUC >= 0.60: {len(okn)} -> {r1b}. Reported as weaker evidence than the numeric test.")
        res["reading1b"] = dict(verdict=r1b, sources_eval=len(okp), sources_ok=len(okn))
    out = m[m["y"] == 1][["pool_id", "source", "compound_id", "smiles", "ec50_uM", "HA", "LE", "pctW", "pctC", "rank_W", "rank_C", "rank_best", "maxsim_lit"]].sort_values("rank_best")
    out.to_csv(R / f"{PFX}_hits_{a.tag}.csv", index=False)
    oj.write_text(json.dumps(res, indent=1, default=float))
    print(f"written {oj.name} and {PFX}_hits_{a.tag}.csv. RETROSPECTIVE: never log these as prospective hits; C stays NOT CONFIRMED.")


def main():
    ap = argparse.ArgumentParser(description="E230 rediscovery dry run")
    sp = ap.add_subparsers(dest="cmd", required=True)
    vparent = argparse.ArgumentParser(add_help=False)
    vparent.add_argument("--variant", choices=["numeric", "binned"], default="numeric")
    sp.add_parser("template", parents=[vparent])
    b = sp.add_parser("build", parents=[vparent])
    b.add_argument("--decoys-per-active", type=int, default=50)
    b.add_argument("--decoys-csv", default=None)
    b.add_argument("--decoy-smiles-col", default="smiles")
    s = sp.add_parser("score", parents=[vparent])
    s.add_argument("--workers", type=int, default=8)
    r = sp.add_parser("readout", parents=[vparent])
    r.add_argument("--tag", required=True)
    a = ap.parse_args()
    global PFX, VARIANT
    VARIANT = a.variant
    PFX = "e230b" if VARIANT == "binned" else "e230"
    R, _ = dirs()
    {"template": cmd_template, "build": cmd_build, "score": cmd_score, "readout": cmd_readout}[a.cmd](a, R)


if __name__ == "__main__":
    main()
