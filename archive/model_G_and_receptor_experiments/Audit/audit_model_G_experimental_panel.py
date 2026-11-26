from pathlib import Path
import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import inchi, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize


ROOT = Path("../Validation Scripts/scripts")
REPORTS = ROOT / "reports"
DATA = ROOT / "data" / "processed"
CHEMBL = ROOT / "data" / "raw" / "chembl"

PANEL_FILE = REPORTS / "model_G_experimental_selection_15.csv"
BENCHMARK_FILE = DATA / "kv7_benchmark_compounds.csv"
DECOY_FILE = DATA / "kv7_decoys.csv"
REVIEW_FILE = CHEMBL / "kv7_activity_review.csv"

OUT_AUDIT = REPORTS / "model_G_compound_readiness_audit.csv"
OUT_EVIDENCE = REPORTS / "model_G_selected_panel_activity_evidence.csv"
OUT_REPORT = REPORTS / "model_G_compound_readiness_audit.txt"


def require_columns(df, columns, filename):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {missing}"
        )


def parse_smiles(smiles):
    if pd.isna(smiles) or not str(smiles).strip():
        return None
    return Chem.MolFromSmiles(str(smiles))


def molecule_key(mol):
    if mol is None:
        return None
    try:
        return inchi.MolToInchiKey(mol)
    except Exception:
        return None


def canonical_smiles(mol):
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def truthy(value):
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def safe_join(values):
    values = sorted({
        str(v).strip()
        for v in values
        if pd.notna(v) and str(v).strip()
    })
    return " | ".join(values)


def main():
    print("Loading selected panel and source datasets...")

    panel = pd.read_csv(PANEL_FILE)
    benchmark = pd.read_csv(BENCHMARK_FILE)
    decoys = pd.read_csv(DECOY_FILE)
    review = pd.read_csv(REVIEW_FILE)

    require_columns(
        panel,
        ["compound_id", "kind", "smiles", "class",
         "experimental_status"],
        str(PANEL_FILE),
    )
    require_columns(
        benchmark,
        ["inchikey", "smiles", "class", "n_measurements",
         "median_pEC50", "n_assays", "assays",
         "from_medium_conf_assay"],
        str(BENCHMARK_FILE),
    )
    require_columns(
        decoys,
        ["decoy_id", "smiles", "decoy_for"],
        str(DECOY_FILE),
    )
    require_columns(
        review,
        ["canonical_smiles", "matched_kcnq_genes",
         "kcnq2_specific", "molecule_chembl_id",
         "target_chembl_id", "target_pref_name_download",
         "assay_chembl_id", "assay_type",
         "assay_description", "standard_type",
         "standard_relation", "standard_value",
         "standard_units", "pchembl_value",
         "activity_comment", "data_validity_comment"],
        str(REVIEW_FILE),
    )

    if len(panel) != 15:
        raise ValueError(
            f"Expected 15 selected compounds, found {len(panel)}"
        )

    if panel["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in selected panel.")

    # ---------------------------------------------------------
    # Prepare source lookup tables
    # ---------------------------------------------------------

    benchmark = benchmark.copy()
    benchmark["source_mol"] = benchmark["smiles"].apply(parse_smiles)
    benchmark["source_inchikey"] = benchmark["source_mol"].apply(
        molecule_key
    )

    decoys = decoys.copy()
    decoys["source_mol"] = decoys["smiles"].apply(parse_smiles)
    decoys["source_inchikey"] = decoys["source_mol"].apply(
        molecule_key
    )

    benchmark_lookup = (
        benchmark.dropna(subset=["inchikey"])
        .drop_duplicates("inchikey")
        .set_index("inchikey")
    )

    decoy_lookup = (
        decoys.dropna(subset=["decoy_id"])
        .drop_duplicates("decoy_id")
        .set_index("decoy_id")
    )

    # ---------------------------------------------------------
    # Derive InChIKeys for ChEMBL review records
    # ---------------------------------------------------------

    print("Calculating ChEMBL structure keys...")

    review = review.copy()
    review["review_mol"] = review["canonical_smiles"].apply(
        parse_smiles
    )
    review["review_inchikey"] = review["review_mol"].apply(
        molecule_key
    )

    # Match review records by exact, isomeric InChIKey.
    review_by_key = {
        key: group.copy()
        for key, group in review.dropna(
            subset=["review_inchikey"]
        ).groupby("review_inchikey")
    }

    # ---------------------------------------------------------
    # Audit each selected compound
    # ---------------------------------------------------------

    audit_rows = []
    evidence_frames = []

    for row in panel.itertuples(index=False):
        compound_id = str(row.compound_id)
        kind = str(row.kind).lower()
        smiles = row.smiles

        mol = parse_smiles(smiles)
        key = molecule_key(mol)
        canon = canonical_smiles(mol)

        valid = mol is not None
        fragments = (
            Chem.GetMolFrags(mol, asMols=False)
            if valid else ()
        )
        fragment_count = len(fragments) if valid else np.nan

        stereo_centers = (
            Chem.FindMolChiralCenters(
                mol,
                includeUnassigned=True,
                includeCIP=True,
            )
            if valid else []
        )

        specified_stereo = sum(
            label != "?"
            for _, label in stereo_centers
        )
        unassigned_stereo = sum(
            label == "?"
            for _, label in stereo_centers
        )

        # Exact source matching
        source_match = False
        source_structure_match = False
        source_class = None
        source_decoy_for = None
        source_measurements = np.nan
        source_median_pEC50 = np.nan
        source_n_assays = np.nan
        source_assays = None
        source_medium_conf = None
        source_fold = np.nan

        if kind == "active":
            if compound_id in benchmark_lookup.index:
                source = benchmark_lookup.loc[compound_id]
                source_match = True
                source_structure_match = (
                    key == source["source_inchikey"]
                )
                source_class = source["class"]
                source_measurements = source["n_measurements"]
                source_median_pEC50 = source["median_pEC50"]
                source_n_assays = source["n_assays"]
                source_assays = source["assays"]
                source_medium_conf = source["from_medium_conf_assay"]
                source_fold = source["fold"]
        elif kind == "decoy":
            if compound_id in decoy_lookup.index:
                source = decoy_lookup.loc[compound_id]
                source_match = True
                source_structure_match = (
                    key == source["source_inchikey"]
                )
                source_decoy_for = source["decoy_for"]
                source_fold = source["fold"]
        else:
            raise ValueError(
                f"Unexpected kind '{kind}' for {compound_id}"
            )

        # Exact ChEMBL review matching
        matching_review = (
            review_by_key.get(key, pd.DataFrame()).copy()
            if key else pd.DataFrame()
        )

        review_rows = len(matching_review)

        if review_rows:
            matching_review["is_kcnq2_specific"] = (
                matching_review["kcnq2_specific"].apply(truthy)
            )

            genes = matching_review["matched_kcnq_genes"].fillna(
                ""
            ).astype(str)

            matching_review["mentions_kcnq2"] = genes.str.contains(
                r"(?i)(?<![A-Z0-9])KCNQ2(?![A-Z0-9])",
                regex=True,
            )

            kcnq2_specific_rows = int(
                matching_review["is_kcnq2_specific"].sum()
            )
            mentions_kcnq2_rows = int(
                matching_review["mentions_kcnq2"].sum()
            )

            target_names = safe_join(
                matching_review["target_pref_name_download"]
            )
            target_genes = safe_join(
                matching_review["matched_kcnq_genes"]
            )
            assay_ids = safe_join(
                matching_review["assay_chembl_id"]
            )
            assay_types = safe_join(
                matching_review["assay_type"]
            )
            standard_types = safe_join(
                matching_review["standard_type"]
            )

            # Preserve all matching review records for manual review.
            evidence = matching_review.copy()
            evidence.insert(0, "selected_compound_id", compound_id)
            evidence.insert(1, "selected_kind", kind)
            evidence.insert(2, "selected_inchikey", key)
            evidence_frames.append(evidence)

        else:
            kcnq2_specific_rows = 0
            mentions_kcnq2_rows = 0
            target_names = ""
            target_genes = ""
            assay_ids = ""
            assay_types = ""
            standard_types = ""

        # Structure-level descriptors
        if valid:
            heavy_atoms = mol.GetNumHeavyAtoms()
            molecular_formula = rdMolDescriptors.CalcMolFormula(mol)
            formal_charge = Chem.GetFormalCharge(mol)
            canonical_duplicate_key = canon
        else:
            heavy_atoms = np.nan
            molecular_formula = None
            formal_charge = np.nan
            canonical_duplicate_key = None

        audit_rows.append({
            "compound_id": compound_id,
            "kind": kind,
            "panel_status": row.experimental_status,
            "panel_class": row["class"] if hasattr(row, "class") else None,
            "smiles": smiles,
            "valid_smiles": valid,
            "inchikey_from_selected_smiles": key,
            "canonical_isomeric_smiles": canon,
            "heavy_atoms_recalculated": heavy_atoms,
            "molecular_formula": molecular_formula,
            "formal_charge_recalculated": formal_charge,
            "fragment_count": fragment_count,
            "multiple_fragments_flag": (
                bool(fragment_count > 1)
                if valid else False
            ),
            "specified_stereocenters": specified_stereo,
            "unassigned_stereocenters": unassigned_stereo,
            "stereochemistry_needs_review": (
                bool(unassigned_stereo > 0)
                if valid else True
            ),
            "source_record_found": source_match,
            "source_structure_matches": source_structure_match,
            "source_class": source_class,
            "source_decoy_for": source_decoy_for,
            "source_measurements": source_measurements,
            "source_median_pEC50": source_median_pEC50,
            "source_n_assays": source_n_assays,
            "source_assays": source_assays,
            "source_medium_conf_assay": source_medium_conf,
            "source_fold": source_fold,
            "chembl_review_rows_exact_structure": review_rows,
            "chembl_kcnq2_specific_rows": kcnq2_specific_rows,
            "chembl_rows_mentioning_kcnq2": mentions_kcnq2_rows,
            "chembl_target_names": target_names,
            "chembl_matched_genes": target_genes,
            "chembl_assay_ids": assay_ids,
            "chembl_assay_types": assay_types,
            "chembl_standard_types": standard_types,
            "structure_duplicate_key": canonical_duplicate_key,
        })

    audit = pd.DataFrame(audit_rows)

    # ---------------------------------------------------------
    # Duplicate structure checks
    # ---------------------------------------------------------

    audit["duplicate_inchikey_count"] = (
        audit.groupby("inchikey_from_selected_smiles")[
            "compound_id"
        ].transform("count")
    )

    audit["duplicate_canonical_smiles_count"] = (
        audit.groupby("structure_duplicate_key")[
            "compound_id"
        ].transform("count")
    )

    audit["duplicate_structure_flag"] = (
        (audit["duplicate_inchikey_count"] > 1)
        | (audit["duplicate_canonical_smiles_count"] > 1)
    )

    # ---------------------------------------------------------
    # Explicit readiness flags
    # ---------------------------------------------------------

    audit["identity_check"] = np.where(
        audit["valid_smiles"]
        & audit["source_record_found"]
        & audit["source_structure_matches"],
        "PASS",
        "FAIL",
    )

    audit["structure_check"] = np.where(
        audit["valid_smiles"]
        & ~audit["multiple_fragments_flag"]
        & ~audit["duplicate_structure_flag"],
        "PASS",
        "REVIEW",
    )

    audit["stereochemistry_check"] = np.where(
        audit["valid_smiles"]
        & (audit["unassigned_stereocenters"] == 0),
        "PASS",
        "REVIEW",
    )

    audit["assay_provenance_check"] = np.where(
        audit["kind"] == "decoy",
        "NOT_APPLICABLE_SYNTHETIC_DECOY",
        np.where(
            audit["chembl_review_rows_exact_structure"] > 0,
            "REVIEW_MATCHED_CHEMBL_RECORDS",
            "NO_EXACT_CHEMBL_STRUCTURE_MATCH",
        ),
    )

    audit["kcnq2_evidence_check"] = np.where(
        audit["kind"] == "decoy",
        "NOT_APPLICABLE_SYNTHETIC_DECOY",
        np.where(
            audit["chembl_kcnq2_specific_rows"] > 0,
            "KCNQ2_SPECIFIC_RECORDS_PRESENT",
            np.where(
                audit["chembl_rows_mentioning_kcnq2"] > 0,
                "KCNQ2_MENTIONED_BUT_NOT_SPECIFIC",
                "NO_MATCHED_KCNQ2_RECORD",
            ),
        ),
    )

    # ---------------------------------------------------------
    # Save all output files
    # ---------------------------------------------------------

    if evidence_frames:
        evidence_all = pd.concat(
            evidence_frames,
            ignore_index=True,
        )
    else:
        evidence_all = pd.DataFrame()

    audit.to_csv(OUT_AUDIT, index=False)
    evidence_all.to_csv(OUT_EVIDENCE, index=False)

    # ---------------------------------------------------------
    # Human-readable summary
    # ---------------------------------------------------------

    lines = [
        "MODEL G — EXPERIMENTAL PANEL COMPOUND READINESS AUDIT",
        "=" * 65,
        "",
        f"Selected compounds: {len(audit)}",
        f"Active candidates: {(audit['kind'] == 'active').sum()}",
        f"Synthetic decoys: {(audit['kind'] == 'decoy').sum()}",
        "",
        "STRUCTURE AND IDENTITY",
        "-" * 65,
        f"Valid SMILES: {int(audit['valid_smiles'].sum())}/{len(audit)}",
        f"Exact source identity passes: {(audit['identity_check'] == 'PASS').sum()}/{len(audit)}",
        f"Multiple-fragment structures: {int(audit['multiple_fragments_flag'].sum())}",
        f"Duplicate structures: {int(audit['duplicate_structure_flag'].sum())}",
        f"Structures with unassigned stereocenters: {int(audit['stereochemistry_needs_review'].sum())}",
        "",
        "CHEMBL ACTIVITY PROVENANCE",
        "-" * 65,
        f"Selected active compounds with exact ChEMBL structure matches: "
        f"{int(((audit['kind'] == 'active') & (audit['chembl_review_rows_exact_structure'] > 0)).sum())}/12",
        f"Active compounds with KCNQ2-specific records: "
        f"{int(((audit['kind'] == 'active') & (audit['chembl_kcnq2_specific_rows'] > 0)).sum())}/12",
        f"Active compounds with records mentioning KCNQ2: "
        f"{int(((audit['kind'] == 'active') & (audit['chembl_rows_mentioning_kcnq2'] > 0)).sum())}/12",
        "",
        "COMPOUND-LEVEL RESULTS",
        "-" * 65,
    ]

    for row in audit.itertuples(index=False):
        lines.append(
            f"{row.compound_id} | {row.kind} | "
            f"identity={row.identity_check} | "
            f"fragments={row.fragment_count} | "
            f"unassigned_stereo={row.unassigned_stereocenters} | "
            f"ChEMBL={row.chembl_review_rows_exact_structure} | "
            f"KCNQ2-specific={row.chembl_kcnq2_specific_rows}"
        )

    lines.extend([
        "",
        "OUTPUT FILES",
        "-" * 65,
        str(OUT_AUDIT),
        str(OUT_EVIDENCE),
        str(OUT_REPORT),
        "",
        "INTERPRETATION NOTES",
        "-" * 65,
        "A ChEMBL structure match is not proof of KCNQ2 opener activity.",
        "KCNQ2-specific records must be interpreted with assay type,",
        "assay description, activity endpoint, and target identity.",
        "A missing ChEMBL match does not prove absence of experimental data.",
        "Synthetic decoys are not experimentally confirmed inactive controls.",
        "No structure has been neutralized, desalted, or otherwise modified.",
    ])

    OUT_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n".join(lines))


if __name__ == "__main__":
    main()