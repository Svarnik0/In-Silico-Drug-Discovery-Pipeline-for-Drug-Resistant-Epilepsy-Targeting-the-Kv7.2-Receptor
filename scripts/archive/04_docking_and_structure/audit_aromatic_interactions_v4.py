from pathlib import Path
import ast
import json
import re
import numpy as np
import pandas as pd
from collections import Counter


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts" / "common.py").exists())

POSE_FILE = ROOT / "reports" / "structural_interaction_fingerprints_pose_level.csv"
COMPOUND_FILE = ROOT / "reports" / "structural_feature_exploration_v4_compound_features.csv"

OUT_RECORDS = ROOT / "reports" / "aromatic_interaction_record_audit.csv"
OUT_POSES = ROOT / "reports" / "aromatic_interaction_pose_audit.csv"
OUT_COMPOUNDS = ROOT / "reports" / "aromatic_interaction_compound_audit.csv"
OUT_SUMMARY = ROOT / "reports" / "aromatic_interaction_audit_summary.txt"


def parse_records(value):
    """Parse a CSV cell containing a list/dict of interaction records."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []

    if isinstance(value, (list, tuple)):
        parsed = value
    elif isinstance(value, dict):
        parsed = [value]
    else:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null", "[]"}:
            return []
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                return []

    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, (list, tuple)):
        return list(parsed)
    return []


def walk_items(obj, prefix=""):
    """Yield nested key/value pairs for diagnostic inspection."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield path, value
            yield from walk_items(value, path)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            path = f"{prefix}[{i}]"
            yield path, value
            yield from walk_items(value, path)


def numeric_values(record):
    values = {}
    for key, value in walk_items(record):
        if isinstance(value, (int, float, np.integer, np.floating)):
            if np.isfinite(value):
                values[key] = float(value)
    return values


def text_values(record):
    values = []
    for key, value in walk_items(record):
        if isinstance(value, str):
            values.append((key, value))
    return values


def likely_residue_strings(record):
    found = []
    for key, value in text_values(record):
        # Catch common residue representations such as A:PHE:305 or PHE305.
        if re.search(r"\b[A-Z]{3}\b", value) and re.search(r"\d+", value):
            found.append(f"{key}={value}")
    return sorted(set(found))


def main():
    if not POSE_FILE.exists():
        raise FileNotFoundError(POSE_FILE)

    poses = pd.read_csv(POSE_FILE)

    required = {"compound_id", "pose_index", "aromatic_interactions"}
    missing = required - set(poses.columns)
    if missing:
        raise ValueError(f"Missing required pose columns: {sorted(missing)}")

    record_rows = []
    pose_rows = []
    key_counts = Counter()
    numeric_key_values = {}
    parse_failures = 0

    for _, row in poses.iterrows():
        records = parse_records(row["aromatic_interactions"])

        raw_cell = row["aromatic_interactions"]
        if isinstance(raw_cell, str) and raw_cell.strip() not in {
            "", "[]", "nan", "None", "null"
        } and not records:
            parse_failures += 1

        pose_id = row["pose_index"]
        compound_id = row["compound_id"]

        pose_rows.append({
            "compound_id": compound_id,
            "pose_index": pose_id,
            "kind": row.get("kind", np.nan),
            "fold": row.get("fold", np.nan),
            "n_aromatic_records": len(records),
            "has_aromatic_record": int(len(records) > 0),
        })

        for record_number, record in enumerate(records):
            if not isinstance(record, dict):
                record = {"raw_record": record}

            for key, _ in walk_items(record):
                key_counts[key] += 1

            nums = numeric_values(record)
            for key, value in nums.items():
                numeric_key_values.setdefault(key, []).append(value)

            row_out = {
                "compound_id": compound_id,
                "pose_index": pose_id,
                "record_number": record_number,
                "record_json": json.dumps(record, default=str),
                "residue_candidates": " | ".join(likely_residue_strings(record)),
            }

            # Preserve top-level fields as separate columns for easier review.
            for key, value in record.items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    row_out[f"field_{key}"] = value
                else:
                    row_out[f"field_{key}"] = json.dumps(value, default=str)

            for key, value in nums.items():
                row_out[f"numeric_{key}"] = value

            record_rows.append(row_out)

    records_df = pd.DataFrame(record_rows)
    pose_df = pd.DataFrame(pose_rows)

    # Aggregate the extracted pose records per compound.
    compound_df = (
        pose_df.groupby("compound_id", as_index=False)
        .agg(
            n_poses=("pose_index", "count"),
            aromatic_pose_count=("has_aromatic_record", "sum"),
            aromatic_pose_fraction=("has_aromatic_record", "mean"),
            aromatic_record_count_total=("n_aromatic_records", "sum"),
            aromatic_record_count_mean=("n_aromatic_records", "mean"),
        )
    )

    # Compare the independently recomputed pose fraction/count with the
    # existing compound-level feature table, if available.
    comparison_text = "Compound feature comparison: not run; feature file absent."
    if COMPOUND_FILE.exists():
        features = pd.read_csv(COMPOUND_FILE)
        if "compound_id" in features.columns:
            keep = ["compound_id"]
            for col in ["aromatic_count_mean", "aromatic_pose_fraction"]:
                if col in features.columns:
                    keep.append(col)

            merged = compound_df.merge(
                features[keep].drop_duplicates("compound_id"),
                on="compound_id",
                how="left",
            )

            comparisons = []
            for recomputed, existing in [
                ("aromatic_record_count_mean", "aromatic_count_mean"),
                ("aromatic_pose_fraction", "aromatic_pose_fraction"),
            ]:
                if existing in merged.columns:
                    valid = merged[[recomputed, existing]].dropna()
                    if len(valid):
                        max_diff = (
                            valid[recomputed] - valid[existing]
                        ).abs().max()
                        comparisons.append(
                            f"{recomputed} vs {existing}: "
                            f"n={len(valid)}, max_abs_difference={max_diff:.8f}"
                        )

            compound_df = merged
            comparison_text = "\n".join(comparisons) or (
                "No matching aromatic feature columns found for comparison."
            )

    records_df.to_csv(OUT_RECORDS, index=False)
    pose_df.to_csv(OUT_POSES, index=False)
    compound_df.to_csv(OUT_COMPOUNDS, index=False)

    summary = []
    summary.append("AROMATIC INTERACTION AUDIT")
    summary.append("=" * 60)
    summary.append(f"Pose rows: {len(poses)}")
    summary.append(f"Unique compounds: {poses['compound_id'].nunique()}")
    summary.append(f"Parsed aromatic records: {len(records_df)}")
    summary.append(
        f"Poses with >=1 aromatic record: "
        f"{int(pose_df['has_aromatic_record'].sum())}"
    )
    summary.append(f"Nonempty cells that failed parsing: {parse_failures}")
    summary.append("")
    summary.append("MOST COMMON RECORD KEYS")
    for key, count in key_counts.most_common(40):
        summary.append(f"{key}: {count}")
    summary.append("")
    summary.append("NUMERIC FIELD RANGES")
    for key, values in sorted(numeric_key_values.items()):
        arr = np.asarray(values, dtype=float)
        summary.append(
            f"{key}: n={len(arr)}, min={arr.min():.4f}, "
            f"median={np.median(arr):.4f}, max={arr.max():.4f}"
        )
    summary.append("")
    summary.append("COMPOUND FEATURE RECOMPUTATION")
    summary.append(comparison_text)
    summary.append("")
    summary.append("IMPORTANT INTERPRETATION")
    summary.append(
        "This script audits saved records and their numerical fields. "
        "It does not establish that ring assignments, aromatic atom typing, "
        "or pi-stacking/T-shaped interaction classifications are chemically valid."
    )

    OUT_SUMMARY.write_text("\n".join(summary), encoding="utf-8")

    print("\n".join(summary[:18]))
    print("\nWrote:")
    print(OUT_RECORDS)
    print(OUT_POSES)
    print(OUT_COMPOUNDS)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()