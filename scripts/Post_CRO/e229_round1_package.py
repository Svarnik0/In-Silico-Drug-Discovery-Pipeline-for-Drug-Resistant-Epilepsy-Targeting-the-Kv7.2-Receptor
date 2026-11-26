#!/usr/bin/env python
"""
E229 (declared in docs/experiment_log.md BEFORE it is run): ROUND-1 CRO PACKAGE = finalised design (build), availability substitution (substitute) and the pre-declared READOUT (readout). Production models untouched; no gate moves; nothing adopted as a model. It only fixes, before any compound is ordered or any lab number exists, the procedure that E219 and E220 left open, and applies the already declared hit rules to the lab file when it arrives. Needs reports\\phase3_table_newC2.csv, reports\\e220_design.csv and scripts\\e214_series_trained_biohaven.py (butina_sim).

COMMANDS
  build       python scripts\\e229_round1_package.py build [--reserve-pairs 20] [--reserve-controls 10]
              Reads reports\\e220_design.csv verbatim (20 HIGH/LOW pairs P01-P20 + 20 matched CONTROLs = the PRIMARY list, 60 compounds). Builds RESERVE pairs and controls by the E220 rules (|dHA| <= 3 pairs from the top 1000, one pair per cluster, no member with Tanimoto >= 0.40 to any compound already in the design; reserve controls = eligible rows beyond rank 1000 matched on logP/HA to the reserve-pair members, Tanimoto < 0.40 to everything chosen). Writes reports\\e229_master.csv (the unblinding key: item, stratum, pair, role PRIMARY/RESERVE, status, smiles, rank_best, logP, HA, MW, blind_id), reports\\e229_order_sheet.csv (PRIMARY only, shuffled with seed 229, blind ids R1-001..R1-060, no stratum, no rank, no logP - only blind_id, smiles, mg requested, vendor_catalog_id left blank), reports\\e229_assay_spec.md and reports\\e229_results_TEMPLATE.csv. Refuses to overwrite e229_master.csv.
  substitute  python scripts\\e229_round1_package.py substitute --unavailable R1-007,R1-031 --reason "vendor out of stock"
              For each unavailable blind id: a PAIR member -> the whole pair is replaced by the next unused RESERVE pair (pairing preserved; the available partner is dropped if not yet ordered; refinement of the E219 rule 'next candidate of the same stratum by the same order'); a CONTROL -> replaced by the next unused RESERVE control. New blind ids continue the numbering (shuffled with the seed), reports\\e229_order_addendum_<k>.csv is written, master updated, reports\\e229_substitution_log.csv appended (id, replaced by, reason, date). If reserves are exhausted it says so and does nothing else. Nothing else may be changed by hand.
  readout     python scripts\\e229_round1_package.py readout --results LAB.csv --tag FINAL
              LAB.csv columns: blind_id, ec50_uM_run1, ec50_uM_run2, parental_active (0/1), and optional emax_pct_ref, purity_pct, w236l_ec50_uM, notes. EC50 empty, '>30' or any value > 30 = inactive. Applies the DECLARED rules below, writes reports\\e229_readout_<tag>.json, reports\\e229_hits_<tag>.csv and prints ready-to-run E228 commands. Refuses to overwrite the same tag.

DECLARED RULES (all inherited, none new except where marked NEW)
 Evaluable: a compound with at least run 1 reported, purity >= 85 % if purity is given (NEW: below that it is excluded from all denominators and listed), and a parental-line result. Missing compounds are listed and excluded.
 HIT (E219): EC50 <= 10 uM in BOTH independent runs AND parental_active == 0. EC50 used downstream = geometric mean of the two runs. A compound with EC50 <= 10 uM in one run only, or active in the parental line, is NOT a hit: it is reported as UNREPRODUCED / NON-SPECIFIC. W236L result is reported, not counted.
 LE-QUALIFIED HIT (E220): a hit with LE = 1.37 x (6 - log10 EC50_uM) / HA >= 0.30.
 E219 TREND (HIGH vs LOW strata, evaluable compounds, all hits): SUPPORTED if h_H > h_L and one-sided Fisher p <= 0.10; REVERSED if h_L > h_H and the reversed one-sided Fisher p <= 0.10; else INCONCLUSIVE (reported with the power of the design as run, p_low 0.05, ratio 2; never read as 'no effect'). Secondary: exact sign test on discordant complete pairs, same alpha.
 E220 ENRICHMENT: MODEL arm (HIGH + LOW) vs CONTROL: MODEL ENRICHED OVER CONTROLS if model hit rate > control hit rate with one-sided Fisher p <= 0.10; evaluated twice, all hits and LE-qualified hits.
 First prospective hit rate of the shortlist procedure: model-arm hits / evaluable with Wilson 95 % interval; zero hits reported as zero.
 HIT FAMILIES (NEW, descriptive): every hit is its own family seed (the design has one compound per chemotype cluster). For each, the command to build an E228 analogue file is printed (Tanimoto >= 0.40 vendor analogues). The E228 module is then run on the families that have >= 8 purchasable analogues; the E228 verdict rule is unchanged (>= 3 evaluable families).
 Replicate concordance (descriptive): Spearman and median fold difference of run 1 vs run 2 on compounds active in both; assay validity: if the median fold difference exceeds 3 or the reference compound (if provided in notes) is off by > 3-fold, readout prints ASSAY QUALITY WARNING and no verdict is withheld but it is flagged in the log.

PREDICTIONS (mine, blind, before any lab number): (1) build produces 20 primary pairs from E220 and >= 10 reserve pairs from the top 1000 (70 %); (2) first-prospective-hit-rate of the model arm <= 10 % (75 %); zero hits among the 40 model-arm compounds (25 %); (3) E219 verdict INCONCLUSIVE (80 %), SUPPORTED (15 %), REVERSED (5 %); (4) E220 verdict not ENRICHED for LE-qualified hits (80 %); (5) >= 1 compound is unavailable at the vendor and needs substitution (60 %).
CAVEATS: n = 20 per stratum detects only large differences; the readout is only as good as the lab file (assay format, counter-screen, purity); sharing the file with the CRO must use e229_order_sheet.csv only (blind), never e229_master.csv.
Usage: see COMMANDS.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # Post_CRO: make the scripts\ modules importable from Post_CRO\
for _d in (_pl.Path(__file__).resolve().parent, _pl.Path(__file__).resolve().parent.parent / "scripts"):
    if _d.is_dir() and str(_d) not in _sys.path: _sys.path.insert(0, str(_d))
import argparse
import datetime as dt
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator
from scipy.stats import binomtest, fisher_exact, spearmanr, binom, hypergeom

from chem_utils import standardize
from common import DIRS, ensure_directories
from e214_series_trained_biohaven import butina_sim

RDLogger.DisableLog("rdApp.*")
GATE, UB, ALPHA = 4.0, 5.45, 0.10
SEED = 229
MASTER_COLS = ["item", "stratum", "pair", "role", "status", "smiles", "rank_best", "logP", "HA", "MW", "blind_id", "replaced_by", "reason"]

SPEC = """# E229 round-1 assay specification (send with e229_order_sheet.csv; never send e229_master.csv)

Purpose: confirm or reject Kv7.2 (KCNQ2) opener activity of 60 blinded compounds at EC50 <= 10 uM, reproducibly and specifically.

REQUIRED
1. Target: human KCNQ2 (Kv7.2) homomeric channel in a stable HEK293 or CHO line. KCNQ2/KCNQ3 heteromer data are welcome in addition, not instead.
2. Format (state which one in the quote): automated patch clamp (preferred) or Tl+ flux. For flux, a parental-line run at the same concentrations is mandatory.
3. Concentration-response: 8 points, 0.01-30 uM (half-log steps), DMSO <= 0.3 %, >= 3 wells (flux) or >= 4 cells (patch) per concentration. Report EC50, Hill slope and Emax relative to the reference opener.
4. Reference/positive control on every plate: retigabine (pore, W236-dependent) or ML213; ICA-069673 as VSD-site reference if available. Report the reference EC50 per run.
5. Two independent runs (separate days, fresh dilutions). A compound counts only if both runs give EC50 <= 10 uM.
6. Counter-screen: every compound in the parental/null line at the top concentration (30 uM) and, for compounds active in the target line, a full curve; report 'parental_active' 0/1 (active = >= 30 % of the reference response or a visible concentration-response).
7. Compound QC: identity (LC-MS) and purity >= 85 % reported per compound; precipitation or solubility problems flagged in notes.
8. Hits (both runs <= 10 uM, parental inactive) receive a W236L-mutant counter-test; reported, not scored.
9. Blinding: the lab sees only blind ids. Results are returned in e229_results_TEMPLATE.csv format, unmodified, including the inactives and failures.
NOT NEEDED: any claim about mechanism, binding site, selectivity over other Kv7 channels (nice to have, outside the decision rules).
"""


def load_vendor(R):
    vt = pd.read_csv(R / "phase3_table_newC2.csv").sort_values("rank_best").reset_index(drop=True)
    vs, keep = [], []
    for i_, s_ in enumerate(vt["smiles"]):
        m_ = standardize(s_) if isinstance(s_, str) else None
        if m_ is not None:
            vs.append(Chem.MolToSmiles(m_))
            keep.append(i_)
    vt = vt.iloc[keep].reset_index(drop=True)
    vt["smi_std"] = vs
    vt["logP"] = [Crippen.MolLogP(Chem.MolFromSmiles(s_)) for s_ in vs]
    vt["HA"] = [Chem.MolFromSmiles(s_).GetNumHeavyAtoms() for s_ in vs]
    vt["MW"] = [Descriptors.MolWt(Chem.MolFromSmiles(s_)) for s_ in vs]
    nf = pd.to_numeric(vt["n_flags"], errors="coerce").fillna(99) if "n_flags" in vt.columns else pd.Series(0, index=vt.index)
    vt["eligible"] = nf == 0
    return vt


def pair_candidates(top, gen):
    t = top.copy().reset_index(drop=True)
    t["cluster"] = butina_sim([gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in t["smi_std"]], 0.40)
    res = []
    for c_, g in t.groupby("cluster"):
        ge = g[g["eligible"]]
        hi = ge[(ge["logP"] >= GATE) & (ge["logP"] <= UB)].sort_values("rank_best")
        lo = ge[ge["logP"] < GATE].sort_values("rank_best")
        best = None
        for _, h in hi.iterrows():
            for _, l in lo.iterrows():
                if abs(h["HA"] - l["HA"]) <= 3:
                    key = max(h["rank_best"], l["rank_best"])
                    if best is None or key < best[0]:
                        best = (key, h, l)
        if best is not None:
            res.append(dict(key=best[0], hi=best[1], lo=best[2]))
    return sorted(res, key=lambda r_: r_["key"])


def row(item, stratum, pair, role, r_):
    return dict(item=item, stratum=stratum, pair=pair, role=role, status="ACTIVE" if role == "PRIMARY" else "RESERVE", smiles=r_["smiles"], rank_best=float(r_["rank_best"]),
                logP=float(r_["logP"]), HA=float(r_["HA"]), MW=float(r_["MW"]), blind_id="", replaced_by="", reason="")


def assign_blind(master, items, start, rng):
    order = list(items)
    rng.shuffle(order)
    for k_, it in enumerate(order):
        master.loc[master["item"] == it, "blind_id"] = f"R1-{start + k_:03d}"
    return [master.loc[master["item"] == it, "blind_id"].iloc[0] for it in order]


def sheet(master, ids, path):
    sub = master.set_index("blind_id").loc[ids].reset_index()
    pd.DataFrame(dict(blind_id=ids, smiles=sub["smiles"].values, mg_requested=5, vendor_catalog_id="")).to_csv(path, index=False)


def cmd_build(a, R):
    if (R / "e229_master.csv").exists():
        raise SystemExit("reports\\e229_master.csv exists: build already done (substitute changes it; no rebuild)")
    base = pd.read_csv(R / "e220_design.csv")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    vt = load_vendor(R)
    rows = []
    for _, r_ in base[base["stratum"].isin(["HIGH", "LOW"])].iterrows():
        rows.append(row(f"{r_['pair']}_{r_['stratum']}", r_["stratum"], r_["pair"], "PRIMARY", r_))
    ctr = base[base["stratum"] == "CONTROL"].reset_index(drop=True)
    for k_, r_ in ctr.iterrows():
        rows.append(row(f"C{k_ + 1:02d}", "CONTROL", f"C{k_ + 1:02d}", "PRIMARY", r_))
    used_smiles = [r["smiles"] for r in rows]
    chosen_fp = [gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in used_smiles]
    cands = pair_candidates(vt.head(1000), gen)
    k_ = 0
    reserve_members = []
    for p_ in cands:
        if k_ >= a.reserve_pairs:
            break
        fps = [gen.GetFingerprint(Chem.MolFromSmiles(p_[x]["smi_std"])) for x in ("hi", "lo")]
        if any(max(DataStructs.BulkTanimotoSimilarity(f_, chosen_fp)) >= 0.40 for f_ in fps):
            continue
        k_ += 1
        for st, key, f_ in (("HIGH", "hi", fps[0]), ("LOW", "lo", fps[1])):
            r_ = p_[key]
            d = dict(smiles=r_["smi_std"], rank_best=r_["rank_best"], logP=r_["logP"], HA=r_["HA"], MW=r_["MW"])
            rows.append(row(f"RP{k_:02d}_{st}", st, f"RP{k_:02d}", "RESERVE", d))
            chosen_fp.append(f_)
            reserve_members.append((st, r_))
    # reserve controls
    pool = vt[(vt["rank_best"] > 1000) & vt["eligible"]].copy().reset_index(drop=True)
    pfp = [gen.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in pool["smi_std"]]
    sc_l, sc_h = max(pool["logP"].std(), 1e-6), max(pool["HA"].std(), 1e-6)
    rng = np.random.default_rng(SEED)
    n_c = 0
    taken = set()
    for i_, (st, tg) in enumerate(reserve_members):
        if n_c >= a.reserve_controls:
            break
        if i_ % 2:
            continue
        dist = np.sqrt(((pool["logP"] - tg["logP"]) / sc_l) ** 2 + ((pool["HA"] - tg["HA"]) / sc_h) ** 2) + rng.uniform(0, 1e-6, len(pool))
        for j in np.argsort(dist.to_numpy()):
            if j in taken or max(DataStructs.BulkTanimotoSimilarity(pfp[j], chosen_fp)) >= 0.40:
                continue
            taken.add(int(j))
            chosen_fp.append(pfp[j])
            n_c += 1
            r_ = pool.iloc[j]
            d = dict(smiles=r_["smi_std"], rank_best=r_["rank_best"], logP=r_["logP"], HA=r_["HA"], MW=r_["MW"])
            rows.append(row(f"RC{n_c:02d}", "CONTROL", f"RC{n_c:02d}", "RESERVE", d))
            break
    master = pd.DataFrame(rows, columns=MASTER_COLS)
    prim = master.loc[master["role"] == "PRIMARY", "item"].tolist()
    ids = assign_blind(master, prim, 1, np.random.default_rng(SEED))
    master.to_csv(R / "e229_master.csv", index=False)
    sheet(master, ids, R / "e229_order_sheet.csv")
    (R / "e229_assay_spec.md").write_text(SPEC, encoding="utf-8")
    pd.DataFrame(columns=["blind_id", "ec50_uM_run1", "ec50_uM_run2", "parental_active", "emax_pct_ref", "purity_pct", "w236l_ec50_uM", "notes"]).to_csv(R / "e229_results_TEMPLATE.csv", index=False)
    n_pp = master[(master["role"] == "PRIMARY") & (master["stratum"] != "CONTROL")]["pair"].nunique()
    n_rp = master[(master["role"] == "RESERVE") & (master["stratum"] != "CONTROL")]["pair"].nunique()
    print(f"primary: {n_pp} pairs + {int((master['stratum'].eq('CONTROL') & master['role'].eq('PRIMARY')).sum())} controls = {len(prim)} compounds; reserve: {n_rp} pairs + {n_c} controls")
    print("written reports\\e229_master.csv (KEEP PRIVATE), e229_order_sheet.csv (send to vendor/CRO), e229_assay_spec.md (send to CRO), e229_results_TEMPLATE.csv")
    if n_pp < 20:
        print("WARNING: fewer than 20 primary pairs in e220_design.csv")


def cmd_substitute(a, R):
    fm = R / "e229_master.csv"
    if not fm.exists():
        raise SystemExit("run build first")
    master = pd.read_csv(fm, dtype={"blind_id": str, "replaced_by": str, "reason": str}, keep_default_na=False)
    for c_ in ("blind_id", "replaced_by", "reason"):
        master[c_] = master[c_].astype(str).replace("nan", "")
    bad = [b.strip() for b in a.unavailable.split(",") if b.strip()]
    log_rows, new_items = [], []
    for b in bad:
        m = master[(master["blind_id"] == b) & (master["status"] == "ACTIVE")]
        if m.empty:
            print(f"  {b}: not an ACTIVE blind id; skipped")
            continue
        r_ = m.iloc[0]
        if r_["stratum"] == "CONTROL":
            res = master[(master["role"] == "RESERVE") & (master["status"] == "RESERVE") & (master["stratum"] == "CONTROL")]
            if res.empty:
                print(f"  {b}: no reserve control left; NOT replaced")
                continue
            new = [res.iloc[0]["item"]]
            old = [r_["item"]]
        else:
            res = master[(master["role"] == "RESERVE") & (master["status"] == "RESERVE") & (master["stratum"] != "CONTROL")]
            if res.empty:
                print(f"  {b}: no reserve pair left; NOT replaced")
                continue
            rp = res.iloc[0]["pair"]
            new = master[(master["pair"] == rp) & (master["role"] == "RESERVE")]["item"].tolist()
            old = master[(master["pair"] == r_["pair"]) & (master["status"] == "ACTIVE")]["item"].tolist()
        master.loc[master["item"].isin(old), ["status", "reason", "replaced_by"]] = ["REPLACED", a.reason, ",".join(new)]
        master.loc[master["item"].isin(new), ["status", "role"]] = ["ACTIVE", "PRIMARY"]
        new_items += new
        log_rows.append(dict(date=dt.date.today().isoformat(), unavailable=b, replaced_items=";".join(old), new_items=";".join(new), reason=a.reason))
        print(f"  {b}: replaced {old} by {new}")
    if not new_items:
        print("nothing replaced")
        return
    start = int(master["blind_id"].str.extract(r"R1-(\d+)")[0].dropna().astype(int).max()) + 1
    k_ = len(list(R.glob("e229_order_addendum_*.csv"))) + 1
    ids = assign_blind(master, new_items, start, np.random.default_rng(SEED + k_))
    master.to_csv(fm, index=False)
    sheet(master, ids, R / f"e229_order_addendum_{k_}.csv")
    fl = R / "e229_substitution_log.csv"
    pd.DataFrame(log_rows).to_csv(fl, mode="a", header=not fl.exists(), index=False)
    print(f"written reports\\e229_order_addendum_{k_}.csv ({len(ids)} compounds), master and substitution log updated")


def fisher_power(n1, n2, pL, pH):
    pm1, pm2 = binom.pmf(np.arange(n1 + 1), n1, pH), binom.pmf(np.arange(n2 + 1), n2, pL)
    pw = 0.0
    for hh in range(1, n1 + 1):
        for hl in range(0, n2 + 1):
            if hh > hl * n1 / max(n2, 1) and hypergeom.sf(hh - 1, n1 + n2, hh + hl, n1) <= ALPHA:
                pw += pm1[hh] * pm2[hl]
    return float(pw)


def wilson(h, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = h / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - w), float(c + w))


def val(x):
    """EC50 value or inf for inactive/missing-as-inactive; nan if not reported"""
    if x is None:
        return np.nan
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return np.nan
    if s.startswith(">"):
        return np.inf
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return np.inf if v > 30 else v


def fish(h1, n1, h2, n2):
    return float(fisher_exact([[h1, n1 - h1], [h2, n2 - h2]], alternative="greater")[1])


def cmd_readout(a, R):
    out_j = R / f"e229_readout_{a.tag}.json"
    if out_j.exists():
        raise SystemExit(f"{out_j.name} exists: choose another --tag")
    master = pd.read_csv(R / "e229_master.csv", keep_default_na=False)
    lab = pd.read_csv(a.results, dtype=str, keep_default_na=False)
    lab["blind_id"] = lab["blind_id"].str.strip()
    m = master[master["status"] == "ACTIVE"].merge(lab, on="blind_id", how="left", suffixes=("", "_lab"))
    for c_ in ("ec50_uM_run1", "ec50_uM_run2", "parental_active", "purity_pct", "w236l_ec50_uM", "notes"):
        if c_ not in m.columns:
            m[c_] = ""
        m[c_] = m[c_].fillna("")
    m["r1"], m["r2"] = m["ec50_uM_run1"].map(val), m["ec50_uM_run2"].map(val)
    m["pur"] = pd.to_numeric(m["purity_pct"], errors="coerce")
    m["par"] = pd.to_numeric(m["parental_active"], errors="coerce")
    notin = m[m["r1"].isna() | m["par"].isna()]
    lowp = m[m["pur"] < 85]
    ev = m[~m.index.isin(notin.index) & ~m.index.isin(lowp.index)].copy()
    both = ev["r1"].le(10) & ev["r2"].le(10)
    ev["HIT"] = both & (ev["par"] == 0)
    ev["status_txt"] = np.where(ev["HIT"], "HIT", np.where(ev["r1"].le(10) | ev["r2"].le(10), np.where(ev["par"] == 1, "NON-SPECIFIC", "UNREPRODUCED"), np.where(ev["par"] == 1, "inactive (parental active)", "inactive")))
    gm = np.sqrt(ev["r1"] * ev["r2"])
    ev["ec50_gm"] = np.where(ev["HIT"], gm, np.nan)
    ev["LE"] = np.where(ev["HIT"], 1.37 * (6 - np.log10(ev["ec50_gm"].astype(float))) / ev["HA"], np.nan)
    ev["LE_HIT"] = ev["HIT"] & (ev["LE"] >= 0.30)
    print(f"READOUT {a.tag}: compounds ordered/active in design {len(m)}; evaluable {len(ev)}; not returned or no parental result {len(notin)}; excluded purity<85 {len(lowp)}")
    for _, r_ in notin.iterrows():
        print(f"   not evaluable: {r_['blind_id']} ({r_['item']})")
    res = dict(tag=a.tag, n_design=int(len(m)), n_evaluable=int(len(ev)), not_evaluable=notin["blind_id"].tolist(), purity_excluded=lowp["blind_id"].tolist())
    mod = ev[ev["stratum"].isin(["HIGH", "LOW"])]
    H, L, C = mod[mod["stratum"] == "HIGH"], mod[mod["stratum"] == "LOW"], ev[ev["stratum"] == "CONTROL"]
    hH, hL, hC = int(H["HIT"].sum()), int(L["HIT"].sum()), int(C["HIT"].sum())
    nH, nL, nC = len(H), len(L), len(C)
    print(f"\nHITS (EC50 <= 10 uM in both runs, parental inactive): HIGH {hH}/{nH}, LOW {hL}/{nL}, CONTROL {hC}/{nC}; LE >= 0.30: HIGH {int(H['LE_HIT'].sum())}, LOW {int(L['LE_HIT'].sum())}, CONTROL {int(C['LE_HIT'].sum())}")
    nm, hm = nH + nL, hH + hL
    lo, hi = wilson(hm, nm)
    print(f"first prospective hit rate of the shortlist procedure (model arm): {hm}/{nm} = {hm / max(nm, 1):.3f} (Wilson 95 % {lo:.3f}-{hi:.3f})" + ("   ZERO HITS" if hm == 0 else ""))
    pT, pR = (fish(hH, nH, hL, nL), fish(hL, nL, hH, nH)) if nH and nL else (float("nan"),) * 2
    verdict = "TREND SUPPORTED" if (hH > hL and pT <= ALPHA) else "TREND REVERSED" if (hL > hH and pR <= ALPHA) else "INCONCLUSIVE"
    pw = fisher_power(nH, nL, 0.05, 0.10) if nH and nL else float("nan")
    print(f"E219: h_H {hH} vs h_L {hL}; one-sided Fisher p (H>L) {pT:.3f}, (L>H) {pR:.3f} -> {verdict}; power of this design at p_low 0.05, ratio 2 = {pw:.2f}")
    prs = mod.groupby("pair")
    a_, b_ = 0, 0
    for _, g in prs:
        if len(g) == 2:
            hh, ll = bool(g[g["stratum"] == "HIGH"]["HIT"].iloc[0]), bool(g[g["stratum"] == "LOW"]["HIT"].iloc[0])
            a_ += int(hh and not ll)
            b_ += int(ll and not hh)
    psign = float(binomtest(a_, a_ + b_, 0.5, alternative="greater").pvalue) if a_ + b_ else float("nan")
    print(f"   secondary paired sign test: discordant pairs HIGH-only {a_}, LOW-only {b_}, one-sided p {psign:.3f}")
    enr = {}
    for nm_, col in (("all hits", "HIT"), ("LE-qualified hits", "LE_HIT")):
        hmod, hct = int(mod[col].sum()), int(C[col].sum())
        p_ = fish(hmod, nm, hct, nC) if nC and nm else float("nan")
        enr[nm_] = dict(model=hmod, n_model=nm, control=hct, n_control=nC, p=p_, verdict="MODEL ENRICHED OVER CONTROLS" if (hmod / max(nm, 1) > hct / max(nC, 1) and p_ <= ALPHA) else "NOT ENRICHED")
        print(f"E220 ({nm_}): model {hmod}/{nm} vs control {hct}/{nC}; one-sided Fisher p {p_:.3f} -> {enr[nm_]['verdict']}")
    act = ev[ev["HIT"]]
    if len(act) >= 3:
        rho = float(spearmanr(act["r1"], act["r2"])[0])
    else:
        rho = float("nan")
    fold = np.maximum(act["r1"], act["r2"]) / np.minimum(act["r1"], act["r2"]) if len(act) else pd.Series(dtype=float)
    mf = float(np.median(fold)) if len(fold) else float("nan")
    warn = bool(len(fold) and mf > 3)
    print(f"replicate concordance among hits: Spearman {rho:.2f}, median fold difference {mf:.2f}" + ("   ASSAY QUALITY WARNING" if warn else ""))
    for _, r_ in ev[ev["status_txt"].isin(["UNREPRODUCED", "NON-SPECIFIC"])].iterrows():
        print(f"   {r_['status_txt']}: {r_['blind_id']} stratum {r_['stratum']} runs {r_['ec50_uM_run1']} / {r_['ec50_uM_run2']} parental {int(r_['par'])}")
    hits = ev[ev["HIT"]][["blind_id", "item", "stratum", "pair", "smiles", "logP", "HA", "r1", "r2", "ec50_gm", "LE", "LE_HIT", "w236l_ec50_uM", "notes"]]
    hits.to_csv(R / f"e229_hits_{a.tag}.csv", index=False)
    print(f"\nHITS table written: reports\\e229_hits_{a.tag}.csv ({len(hits)} hits). Hit families for round 2 (E228):")
    for k_, (_, r_) in enumerate(hits.iterrows(), 1):
        print(f"   python scripts\\e228_make_analogue_file.py --hit-smiles \"{r_['smiles']}\" --out e228_files\\analogues_{a.tag}_hit{k_}.csv    # {r_['blind_id']} {r_['stratum']} EC50 {r_['ec50_gm']:.2f} uM, LE {r_['LE']:.2f}")
    res.update(hits=dict(HIGH=[hH, nH], LOW=[hL, nL], CONTROL=[hC, nC]), hit_rate_model=[hm, nm, lo, hi], E219=dict(p_trend=pT, p_reversed=pR, verdict=verdict, power=pw), paired=dict(high_only=a_, low_only=b_, p=psign), E220=enr,
               replicate=dict(spearman=rho, median_fold=mf, warning=warn), n_hits=int(len(hits)), n_LE_hits=int(ev["LE_HIT"].sum()))
    out_j.write_text(json.dumps(res, indent=1, default=float))
    print(f"written {out_j.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--reserve-pairs", type=int, default=20)
    b.add_argument("--reserve-controls", type=int, default=10)
    s = sp.add_parser("substitute")
    s.add_argument("--unavailable", required=True)
    s.add_argument("--reason", required=True)
    r = sp.add_parser("readout")
    r.add_argument("--results", required=True)
    r.add_argument("--tag", required=True)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    {"build": cmd_build, "substitute": cmd_substitute, "readout": cmd_readout}[a.cmd](a, R)


if __name__ == "__main__":
    main()
