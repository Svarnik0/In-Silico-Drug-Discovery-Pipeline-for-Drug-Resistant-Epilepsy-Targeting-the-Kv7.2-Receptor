"""
Phase 1 evidence layer: is Kv7 (KCNQ2/KCNQ3) expressed in resected epilepsy tissue, and what does the
efflux-transporter / cell-type / inflammation context look like?

DESCRIPTIVE panel analysis, not transcriptome-wide differential expression. The public resected-tissue datasets
are small and nearly all patients are drug-resistant, so they cannot isolate what makes a patient resistant.
They CAN show whether the target is present and how it compares with known anti-seizure-drug targets and
reference genes.

Count input (one of):
  --counts FILE      matrix, genes x samples. featureCounts files (with '#' header line and Chr/Start/End/Strand/Length
                     columns) are recognised; if gene Length is present, TPM is used, otherwise CPM.
  --counts-dir DIR   folder of per-sample files (e.g. extracted GEO *_RAW.tar): first column = gene, last column = count
                     (change with --value-col). Sample names are taken from the GSM number in each file name.
Sample table:
  --samples FILE     data/processed/geo/<GSE>_samples_template.csv
  --use-suggested-groups   fill empty 'group' cells from 'suggested_group'
  --sample-map FILE  optional CSV (column,sample_id) to force count-column -> sample matches
  --patient-from-key REGEX   regex with one capture group applied to each count-column key to fill patient_id,
                     e.g. "[CH](\\d+)$" for names like CHKJ-C10 / CHKJ-H10 (pairs cortex and hippocampus)
Other:
  --gene-map FILE    TSV/CSV with columns gene_id,symbol (otherwise the HGNC table is downloaded for Ensembl IDs)
  --compare A B      log2 fold-change + paired Wilcoxon (if patient_id filled, >=5 pairs) or Mann-Whitney
  --normalize-to GENE   also test each gene's log2 ratio to this marker (e.g. RBFOX3, a neuron marker). This separates
                     'fewer neurons in the tissue' (hippocampal sclerosis) from 'less expression per neuron'.
  --match-leftovers  if count columns are left unmatched and exactly as many samples are left in ONE identical group
                     (e.g. 2 control samples), pair them in order. Safe for group-level results; a warning is printed.
  --lengths-from FILE  featureCounts file whose gene Length column is used to compute TPM for count files that have no
                     lengths (e.g. use the GSE134697 matrix for GSE127871; same Ensembl gene IDs)

Outputs in reports/: expression_<name>_panel_summary.csv, _panel_per_sample.csv, _panel_heatmap.png, _compare_*.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import DIRS, ensure_directories, make_session

HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
ANNOTATION = ["Chr", "Start", "End", "Strand", "Length"]

PANEL = {
    "kv7": ["KCNQ1", "KCNQ2", "KCNQ3", "KCNQ4", "KCNQ5"],
    "efflux": ["ABCB1", "ABCG2", "ABCC1", "ABCC2", "ABCC4", "ABCC5"],
    "asm_targets": ["SCN1A", "SCN2A", "SCN8A", "GABRA1", "GABRG2", "SV2A", "CACNA2D1"],
    "cell_type": ["RBFOX3", "SLC17A7", "GAD1", "GFAP", "AIF1", "P2RY12", "MOBP", "CLDN5"],
    "inflammation": ["IL1B", "IL6", "TNF", "NLRP3"],
    "reference": ["TBP", "GAPDH", "ACTB"],
}
CATEGORY = {gene: cat for cat, genes in PANEL.items() for gene in genes}


# ----------------------------------------------------------------------------- loading
def load_matrix(path, sep=None):
    """Return (counts, lengths-or-None) from a genes x samples file."""
    if sep is None:
        sep = "," if re.search(r"\.csv(\.gz)?$", str(path), re.I) else "\t"
    df = pd.read_csv(path, sep=sep, comment="#", index_col=0, compression="infer", low_memory=False)
    df.index = df.index.astype(str)
    df = df[~df.index.duplicated(keep="first")]
    lengths = pd.to_numeric(df["Length"], errors="coerce") if "Length" in df.columns else None
    df = df.drop(columns=[c for c in ANNOTATION if c in df.columns])
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    return df, lengths


def load_counts_dir(directory, value_col=-1):
    series = {}
    for path in sorted(Path(directory).glob("*")):
        match = re.search(r"(GSM\d+)", path.name)
        if not path.is_file() or not match:
            continue
        table = pd.read_csv(path, sep=None, engine="python", header=None, comment="#", compression="infer")
        if pd.to_numeric(table.iloc[0, value_col], errors="coerce") != pd.to_numeric(table.iloc[0, value_col], errors="coerce"):
            table = table.iloc[1:]  # first row is a header
        values = pd.to_numeric(table.iloc[:, value_col], errors="coerce")
        series[match.group(1)] = pd.Series(values.values, index=table.iloc[:, 0].astype(str).values)
    if not series:
        raise SystemExit(f"No per-sample files with a GSM number found in {directory}")
    df = pd.DataFrame(series)
    return df[~df.index.duplicated(keep="first")], None


# ----------------------------------------------------------------------------- gene IDs
def get_symbol_mapping(index, gene_map_path):
    ids = pd.Series(index)
    if not ids.str.startswith("ENSG").mean() > 0.5:
        return None
    if gene_map_path:
        gm = pd.read_csv(gene_map_path, sep=None, engine="python")
        gm["gene_id"] = gm["gene_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)
        return dict(zip(gm["gene_id"], gm["symbol"]))
    print("Gene IDs look like Ensembl; using the HGNC table for ID -> symbol mapping ...")
    cache = DIRS["geo_raw"] / "hgnc_complete_set.txt"
    if not cache.exists():
        response = make_session("KCNQ2-Phase1/1.0").get(HGNC_URL, timeout=120)
        response.raise_for_status()
        cache.write_bytes(response.content)
    hgnc = pd.read_csv(cache, sep="\t", low_memory=False).dropna(subset=["ensembl_gene_id", "symbol"])
    return dict(zip(hgnc["ensembl_gene_id"], hgnc["symbol"]))


def to_symbols(df, mapping):
    if mapping is None:
        return df
    stripped = df.index.to_series().str.replace(r"\.\d+$", "", regex=True)
    symbols = stripped.map(mapping)
    out = df.copy()
    out.index = symbols.fillna("").values
    out = out[out.index != ""]
    return out.groupby(level=0).sum()  # additive for counts, CPM and TPM


# ----------------------------------------------------------------------------- sample matching
def candidate_keys(column):
    name = Path(str(column).replace("\\", "/")).name
    stem = re.sub(r"\.(bam|txt|tsv|csv|gz)$", "", name, flags=re.I)
    keys = [str(column), name, stem]
    token = re.search(r"[A-Za-z]+-[A-Za-z]*\d+", stem)  # e.g. CHKJ-C10 or CTRL-00001
    if token:
        keys.append(token.group(0))
        keys.append(token.group(0).split("-", 1)[1])  # e.g. C10
    gsm = re.search(r"GSM\d+", stem)
    if gsm:
        keys.insert(0, gsm.group(0))
    return [k for k in dict.fromkeys(keys) if k]


def match_samples(columns, samples, sample_map_path, match_leftovers=False):
    text_cols = [c for c in samples.columns if c not in ("suggested_group", "group", "patient_id")]
    blob = samples[text_cols].astype(object).fillna("").astype(str).agg(" | ".join, axis=1)
    forced = {}
    if sample_map_path:
        sm = pd.read_csv(sample_map_path)
        forced = dict(zip(sm["column"], sm["sample_id"]))
    matched, keys_used = {}, {}
    for column in columns:
        hit = None
        if column in forced:
            hit = samples.index[samples["sample_id"] == forced[column]]
            hit = hit[0] if len(hit) else None
        else:
            for key in candidate_keys(column):
                pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![0-9])", re.I)
                found = [i for i, t in blob.items() if pattern.search(t)]
                if len(found) == 1:
                    hit, keys_used[column] = found[0], key
                    break
        if hit is not None:
            matched[column] = hit
    if match_leftovers:
        left_cols = [c for c in columns if c not in matched]
        left_rows = [i for i in samples.index if i not in set(matched.values())]
        if left_cols and len(left_cols) == len(left_rows) and samples.loc[left_rows, "group"].nunique() == 1:
            for column, row in zip(left_cols, left_rows):
                matched[column] = row
                print(f"NOTE: assigned leftover column {Path(str(column).replace(chr(92), '/')).name} -> "
                      f"{samples.loc[row, 'sample_id']} (arbitrary within identical group '{samples.loc[row, 'group']}')")
        elif left_cols:
            print(f"--match-leftovers not applied: {len(left_cols)} unmatched columns vs {len(left_rows)} unmatched samples, "
                  "or those samples are not all in one group.")
    if len(set(matched.values())) != len(matched):
        print("WARNING: several count columns matched the same sample; check --sample-map.")
    return matched, keys_used


def benjamini_hochberg(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = np.minimum(ranked, 1.0)
    return out


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--counts")
    src.add_argument("--counts-dir")
    parser.add_argument("--value-col", type=int, default=-1)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--use-suggested-groups", action="store_true")
    parser.add_argument("--sample-map")
    parser.add_argument("--patient-from-key")
    parser.add_argument("--sep", default=None)
    parser.add_argument("--gene-map")
    parser.add_argument("--compare", nargs=2, metavar=("GROUP_A", "GROUP_B"))
    parser.add_argument("--normalize-to", default=None)
    parser.add_argument("--match-leftovers", action="store_true")
    parser.add_argument("--lengths-from")
    args = parser.parse_args()

    from scipy import stats

    ensure_directories()
    samples = pd.read_csv(args.samples)
    samples["group"] = samples["group"].astype(object).fillna("").astype(str)
    samples["patient_id"] = samples["patient_id"].astype(object).fillna("").astype(str)
    if args.use_suggested_groups:
        empty = samples["group"] == ""
        samples.loc[empty, "group"] = samples.loc[empty, "suggested_group"]
    if (samples["group"] == "").all():
        raise SystemExit("The 'group' column is empty. Fill it in, or pass --use-suggested-groups.")

    counts, lengths = load_matrix(args.counts, args.sep) if args.counts else load_counts_dir(args.counts_dir, args.value_col)

    if lengths is None and args.lengths_from:
        lengths = load_matrix(args.lengths_from)[1]
        if lengths is None:
            raise SystemExit("--lengths-from file has no 'Length' column (expected a featureCounts matrix).")
        print("Using gene lengths from", args.lengths_from)
    matched, keys_used = match_samples(list(counts.columns), samples, args.sample_map, args.match_leftovers)
    if not matched:
        print("No count column matched a sample. Example count columns:", list(counts.columns[:3]))
        print("Example sample rows:\n", samples.drop(columns=["suggested_group", "group", "patient_id"]).head(3).to_string())
        raise SystemExit("Provide --sample-map (CSV with columns: column,sample_id) or edit the samples file.")
    unmatched = [c for c in counts.columns if c not in matched]
    if unmatched:
        print(f"WARNING: {len(unmatched)} count columns matched no sample and are ignored: {unmatched[:3]} ...")
    counts = counts[list(matched)]
    meta = samples.loc[list(matched.values())].copy()
    meta.index = list(matched)
    if args.patient_from_key:
        for column in meta.index:
            key = keys_used.get(column) or column
            found = re.search(args.patient_from_key, key)
            if found and meta.loc[column, "patient_id"] == "":
                meta.loc[column, "patient_id"] = found.group(1)
    meta["group"] = meta["group"].replace("", "ungrouped")

    # --- normalisation (before collapsing gene IDs, so TPM stays additive)
    keep = counts.index if lengths is None else lengths.reindex(counts.index).gt(0).fillna(False)
    counts = counts.loc[keep] if lengths is not None else counts
    if lengths is not None:
        lengths = lengths.reindex(counts.index)
        rate = counts.div(lengths / 1e3, axis=0)
        expr, unit = rate / rate.sum(axis=0) * 1e6, "TPM"
    else:
        expr, unit = counts / counts.sum(axis=0) * 1e6, "CPM"
    if not ((counts.fillna(0) % 1) == 0).all().all():
        print("WARNING: values are not integers; this assumes raw counts. Interpret with care.")

    mapping = get_symbol_mapping(counts.index, args.gene_map)
    expr = to_symbols(expr, mapping)
    print(f"{expr.shape[0]} genes x {expr.shape[1]} samples; unit = {unit}; groups:\n{meta['group'].value_counts().to_string()}")
    if args.patient_from_key or (meta["patient_id"] != "").any():
        print("patients with a patient_id:", int((meta["patient_id"] != "").sum()))

    log_expr = np.log2(expr + 1)
    percentile = expr.where(expr > 0).rank(pct=True) * 100

    present = [g for g in CATEGORY if g in expr.index]
    missing = [g for g in CATEGORY if g not in expr.index]
    if missing:
        print("Panel genes not found:", ", ".join(missing))

    rows = []
    for gene in present:
        for column in expr.columns:
            rows.append({"gene": gene, "category": CATEGORY[gene], "sample": column, "group": meta.loc[column, "group"],
                         "patient_id": meta.loc[column, "patient_id"], "expr": expr.loc[gene, column],
                         "log2_expr": log_expr.loc[gene, column], "percentile": percentile.loc[gene, column]})
    long = pd.DataFrame(rows)
    summary = (long.groupby(["category", "gene", "group"])
                   .agg(n=("expr", "size"), **{f"mean_{unit}": ("expr", "mean")}, mean_log2=("log2_expr", "mean"),
                        mean_percentile=("percentile", "mean")).reset_index())
    tbp = summary[summary.gene == "TBP"].set_index("group")[f"mean_{unit}"].to_dict()
    summary["above_TBP"] = summary.apply(lambda r: bool(r[f"mean_{unit}"] > tbp.get(r.group, np.inf)), axis=1)

    base = DIRS["reports"] / f"expression_{args.name}"
    summary.round(3).to_csv(f"{base}_panel_summary.csv", index=False)
    long.round(4).to_csv(f"{base}_panel_per_sample.csv", index=False)

    print(f"\n=== Kv7 family (mean {unit}; above_TBP = more abundant than the TBP reference gene) ===")
    print(summary[summary.category == "kv7"].round(2).to_string(index=False))
    print("\n=== Efflux transporters ===")
    print(summary[summary.category == "efflux"].round(2).to_string(index=False))
    if {"ABCB1", "CLDN5"} <= set(present):
        rho, p = stats.spearmanr(expr.loc["ABCB1"], expr.loc["CLDN5"])
        print(f"\nABCB1 vs CLDN5 (endothelial marker) across samples: Spearman rho={rho:.2f}, p={p:.3g}"
              "\n -> a strong positive value means bulk ABCB1 mostly reflects blood-vessel content, not neurons.")

    if args.compare:
        a, b = args.compare
        cols_a, cols_b = meta.index[meta.group == a], meta.index[meta.group == b]
        if len(cols_a) == 0 or len(cols_b) == 0:
            raise SystemExit(f"Group not found. Available: {sorted(meta.group.unique())}")
        pid = meta["patient_id"]
        common = sorted(set(pid[cols_a]) & set(pid[cols_b]) - {""})
        paired = len(common) >= 5

        def test_values(values):
            """mean difference (A - B) and p-value for one gene's values across samples."""
            if paired:
                xa = np.array([values[[c for c in cols_a if pid[c] == p_][0]] for p_ in common])
                xb = np.array([values[[c for c in cols_b if pid[c] == p_][0]] for p_ in common])
                try:
                    p_value = stats.wilcoxon(xa, xb).pvalue
                except ValueError:
                    p_value = np.nan
                return float(np.mean(xa - xb)), p_value, f"paired Wilcoxon (n={len(common)})"
            xa, xb = values[cols_a], values[cols_b]
            p_value = stats.mannwhitneyu(xa, xb).pvalue if len(xa) > 1 and len(xb) > 1 else np.nan
            return float(xa.mean() - xb.mean()), p_value, f"Mann-Whitney (n={len(xa)} vs {len(xb)})"

        marker = args.normalize_to
        if marker and marker not in log_expr.index:
            print(f"--normalize-to {marker}: gene not found; skipping normalisation.")
            marker = None
        result_rows = []
        for gene in present:
            diff, p_value, test = test_values(log_expr.loc[gene])
            row = {"gene": gene, "category": CATEGORY[gene], "log2FC_mean_diff": diff, "p": p_value, "test": test}
            if marker:
                if gene == marker:
                    row.update({f"log2FC_vs_{marker}": np.nan, f"p_vs_{marker}": np.nan})
                else:
                    d2, p2, _ = test_values(log_expr.loc[gene] - log_expr.loc[marker])
                    row.update({f"log2FC_vs_{marker}": d2, f"p_vs_{marker}": p2})
            result_rows.append(row)
        result = pd.DataFrame(result_rows)
        for pcol, qcol in [("p", "q_BH")] + ([(f"p_vs_{marker}", f"q_vs_{marker}")] if marker else []):
            valid = result[pcol].notna()
            result.loc[valid, qcol] = benjamini_hochberg(result.loc[valid, pcol])
        result.round(4).to_csv(f"{base}_compare_{a}_vs_{b}.csv", index=False)
        print(f"\n=== {a} vs {b} (positive = higher in {a}) ===")
        print(result.round(3).to_string(index=False))
        if marker:
            print(f"\n'*_vs_{marker}' columns test log2(gene/{marker}): a difference there is NOT explained by "
                  f"{marker}-positive cell loss alone.")
        print("Caution: small groups, panel-level testing only; treat as descriptive.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pivot = summary.pivot_table(index="gene", columns="group", values="mean_log2").reindex(present)
        fig, ax = plt.subplots(figsize=(1.6 + 1.3 * pivot.shape[1], 0.28 * len(pivot) + 1.5))
        image = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(pivot.shape[1]), pivot.columns, rotation=30, ha="right")
        ax.set_yticks(range(pivot.shape[0]), [f"{g} ({CATEGORY[g]})" for g in pivot.index], fontsize=8)
        fig.colorbar(image, ax=ax, label=f"mean log2({unit}+1)")
        fig.tight_layout()
        fig.savefig(f"{base}_panel_heatmap.png", dpi=150)
        print("Saved heatmap:", f"{base}_panel_heatmap.png")
    except ImportError:
        print("matplotlib not installed; skipped heatmap.")
    print("Saved tables in", DIRS["reports"])


if __name__ == "__main__":
    main()