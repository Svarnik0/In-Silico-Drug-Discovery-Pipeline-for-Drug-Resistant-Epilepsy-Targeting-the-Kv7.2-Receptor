#!/usr/bin/env python
r"""
E52: what is in the BindingDB KCNQ extract? (descriptive; rules declared in docs/experiment_log.md before the run)
Reads data/external/bindingdb_kcnq.tsv (from bindingdb_extract.py) and, per patent / article, reports how many KCNQ2/KCNQ3 rows and compounds it holds, how many have an EC50 <= 10 uM
(candidate positives), how many are clearly inactive (EC50 > 30 uM or '>' qualifier with a value >= 30 uM), and - the point of this script - how many of the candidate positives are NEW:
  not in our ChEMBL Kv7 benchmark (connectivity key, all classes) and novel against the HTS positives (max Morgan-r2 Tanimoto < 0.40 AND Murcko scaffold absent from the HTS set; the G-C definition).
Independent series = Butina clusters at Tanimoto >= 0.50 of the new candidate positives (declared in the log). Nothing here is a verified dataset: BindingDB values and SMILES must be checked against the cited source.
Usage: python scripts/bindingdb_worklist.py [--tsv data/external/bindingdb_kcnq.tsv]
Output: reports/bindingdb_worklist.csv (one row per patent/article), reports/bindingdb_candidates.csv (one row per compound and source).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

try:
    from common import DIRS
    P, R = DIRS["processed"], DIRS["reports"]
except Exception:  # noqa: BLE001
    P, R = Path("data/processed"), Path("reports")
RDLogger.DisableLog("rdApp.*")
NOVEL_SIM, CLUSTER_SIM, POS_UM, NEG_UM = 0.40, 0.50, 10.0, 30.0
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def col(df, *subs):
    for s in subs:
        for c in df.columns:
            if s.lower() in c.lower():
                return c
    return None


def parse_value(x):
    """'>10000' -> ('>', 10000.0); '1.5E+3' -> ('', 1500.0); unparseable -> ('', nan). Values in nM."""
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return "", float("nan")
    q = s[0] if s[0] in "<>~=" else ""
    try:
        return q, float(re.sub(r"[^0-9eE+\-.]", "", s[len(q):]))
    except ValueError:
        return q, float("nan")


def prep(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        m = rdMolStandardize.LargestFragmentChooser().choose(rdMolStandardize.Cleanup(m))
    except Exception:  # noqa: BLE001
        pass
    return m


def key(m):
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:  # noqa: BLE001
        return None


def scaf(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:  # noqa: BLE001
        return ""


def butina(fps, thr):
    if len(fps) < 2:
        return [0] * len(fps)
    d = []
    for i in range(1, len(fps)):
        d.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    lab = [0] * len(fps)
    for k, members in enumerate(Butina.ClusterData(d, len(fps), 1 - thr, isDistData=True)):
        for i in members:
            lab[i] = k
    return lab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv", default="data/external/bindingdb_kcnq.tsv")
    a = ap.parse_args()
    R.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.tsv, sep="\t", dtype=str, quoting=3, on_bad_lines="skip")
    c_smi, c_tn, c_ec, c_pat = col(df, "Ligand SMILES"), col(df, "Target Name"), col(df, "EC50"), col(df, "Patent Number")
    c_doi, c_pm, c_inst = col(df, "Article DOI"), col(df, "PMID"), col(df, "Institution")
    c_org, c_src = col(df, "Source Organism"), col(df, "Curation/DataSource")
    c_ic, c_ln, c_mid, c_edoi = col(df, "IC50"), col(df, "Ligand Name"), col(df, "MonomerID"), col(df, "Entry DOI")
    print(f"{len(df)} rows. Columns used: SMILES={c_smi}, target={c_tn}, EC50={c_ec}, patent={c_pat}, DOI={c_doi}, PMID={c_pm}, institution={c_inst}, organism={c_org}")
    if not (c_smi and c_ec):
        raise SystemExit("SMILES or EC50 column not found: send me the header line of the TSV.")
    print("Target names:\n" + df[c_tn].value_counts().head(8).to_string())
    is_k2 = df[c_tn].fillna("").str.contains(r"member 2|KCNQ2", case=False, regex=True)
    print(f"Rows whose target is not KCNQ2 or KCNQ2/3 (e.g. KCNQ3/5 only) are dropped: {int((~is_k2).sum())} of {len(df)}")
    df = df[is_k2].reset_index(drop=True)
    if c_org:
        print("Organisms:\n" + df[c_org].value_counts().head(5).to_string())
    g = lambda r, c: (r[c] if c and isinstance(r[c], str) and r[c].strip() else "")
    df["source"] = [g(r, c_pat) or g(r, c_doi) or ("PMID " + g(r, c_pm) if g(r, c_pm) else "unknown") for _, r in df.iterrows()]
    q_v = df[c_ec].map(parse_value)
    df["qual"], df["ec50_nM"] = [x[0] for x in q_v], [x[1] for x in q_v]
    df["ic50_nM"] = [parse_value(x)[1] for x in df[c_ic]] if c_ic else np.nan

    bench = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    chembl_keys = {key(m) for m in map(prep, bench["smiles"]) if m is not None}
    split = pd.read_csv(P / "hts_split.csv")
    hts_mols = [m for m in map(prep, split.loc[split["label"] == 1, "smiles_std"]) if m is not None]
    hts_fps = [GEN.GetFingerprint(m) for m in hts_mols]
    hts_scaf = {scaf(m) for m in map(prep, split["smiles_std"]) if m is not None}
    print(f"Reference sets: {len(chembl_keys)} ChEMBL Kv7 compounds, {len(hts_fps)} HTS positives")

    rows = []
    for (src, smi), grp in df.groupby(["source", c_smi]):
        m = prep(smi)
        if m is None:
            continue
        okrows = grp[(grp["qual"].isin(["", "="])) & grp["ec50_nM"].notna()]
        gt = grp[(grp["qual"] == ">") & grp["ec50_nM"].notna()]["ec50_nM"]
        best_uM = float(okrows["ec50_nM"].min()) / 1000 if len(okrows) else float("nan")
        gt_uM = float(gt.max()) / 1000 if len(gt) else float("nan")
        ic_ok = grp["ic50_nM"].dropna() if "ic50_nM" in grp else pd.Series(dtype=float)
        ic_uM = float(ic_ok.min()) / 1000 if (len(ic_ok) and not len(okrows)) else float("nan")
        best_row = okrows.loc[okrows["ec50_nM"].idxmin()] if len(okrows) else grp.iloc[0]
        tn = str(best_row[c_tn])
        channel = "KCNQ2/3" if re.search(r"member 2/3|KCNQ3", tn, re.I) else "KCNQ2"
        first = lambda c: (grp[c].dropna().iloc[0] if c and grp[c].notna().any() else "")
        fp = GEN.GetFingerprint(m)
        sim = max(DataStructs.BulkTanimotoSimilarity(fp, hts_fps))
        k = key(m)
        rows.append({"source": src, "institution": first(c_inst), "ligand_name": first(c_ln), "monomer_id": first(c_mid), "entry_doi": first(c_edoi),
                     "smiles": Chem.MolToSmiles(m), "channel": channel, "target_name": tn, "n_rows": len(grp), "ec50_uM": best_uM, "gt_uM": gt_uM, "ic50_only_uM": ic_uM,
                     "positive": bool(best_uM <= POS_UM), "inactive": bool(best_uM > NEG_UM or gt_uM >= NEG_UM),
                     "in_chembl_set": k in chembl_keys, "sim_hts": round(float(sim), 3), "new_scaffold": scaf(m) not in hts_scaf})
    c = pd.DataFrame(rows)
    c["novel_vs_hts"] = (c["sim_hts"] < NOVEL_SIM) & c["new_scaffold"]
    c["new_positive"] = c["positive"] & ~c["in_chembl_set"] & c["novel_vs_hts"]
    c["cluster"] = -1
    npos = c[c["new_positive"]]
    if len(npos):
        c.loc[npos.index, "cluster"] = butina([GEN.GetFingerprint(Chem.MolFromSmiles(x)) for x in npos["smiles"]], CLUSTER_SIM)
    c.to_csv(R / "bindingdb_candidates.csv", index=False)

    def clusters(sub):
        if sub.empty:
            return 0
        return len(set(butina([GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in sub["smiles"]], CLUSTER_SIM)))
    w = []
    for src, s in c.groupby("source"):
        np_ = s[s["new_positive"]]
        w.append({"source": src, "institution": s["institution"].iloc[0], "rows": int(s["n_rows"].sum()), "compounds": len(s), "ec50_le_10uM": int(s["positive"].sum()),
                  "inactive_gt_30uM": int(s["inactive"].sum()), "in_chembl_set": int(s["in_chembl_set"].sum()), "new_positives": len(np_),
                  "new_murcko_scaffolds": int(np_["smiles"].map(lambda x: scaf(Chem.MolFromSmiles(x))).nunique()), "new_clusters_0.5": int(np_["cluster"].nunique()), "kcnq2_homomer": int((s["channel"] == "KCNQ2").sum()), "ic50_only": int(s["ic50_only_uM"].notna().sum())})
    w = pd.DataFrame(w).sort_values("new_positives", ascending=False)
    w.to_csv(R / "bindingdb_worklist.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n== Per patent / article ==")
    print(w.to_string(index=False, max_colwidth=40))
    allnew = c[c["new_positive"]]
    print("\n== Funnel (compounds) ==")
    print(f"unique compound-source pairs {len(c)}; with a numeric EC50 {int(c['ec50_uM'].notna().sum())}; EC50 <= 10 uM {int(c['positive'].sum())}; "
          f"of those already in our ChEMBL set {int((c['positive'] & c['in_chembl_set']).sum())}; novel vs HTS {int((c['positive'] & ~c['in_chembl_set'] & c['novel_vs_hts']).sum())}")
    print(f"NEW candidate positives {len(allnew)}; Murcko scaffolds {allnew['smiles'].map(lambda x: scaf(Chem.MolFromSmiles(x))).nunique()}; independent series (Butina {CLUSTER_SIM}, pooled across patents) {allnew['cluster'].nunique()}; "
          f"candidate inactives (> 30 uM) {int(c['inactive'].sum())}")
    top = w.iloc[0]
    print(f"Share of new positives from the largest source ({top['source']}): {100 * top['new_positives'] / max(len(allnew), 1):.0f} %; source families with new positives: {int((w['new_positives'] > 0).sum())}")
    print("\nThese are BindingDB values: verify a sample against the cited source before any use. Tier reading (declared in the log): 2-5 series descriptive, 6-9 intermediate, 10-20 modest, 21-29 exploratory, 30+ candidate G-C replacement.")
    print("Saved reports/bindingdb_worklist.csv and reports/bindingdb_candidates.csv")


if __name__ == "__main__":
    main()
