#!/usr/bin/env python
r"""
E53: draw the spot-check sample for the BindingDB rows (declared in docs/experiment_log.md before the sample is drawn).
Reads reports/bindingdb_candidates.csv (from bindingdb_worklist.py) and writes reports/verification_sample.csv for an AI model (or a person) with patent access.
Per source: up to 10 NEW candidate positives, drawn round-robin across the source's clusters in random order (seed 2026), so the sample spans the chemistry and not only the biggest cluster;
up to 3 candidate inactives (> 30 uM); up to 5 'IC50-only' rows (BindingDB stored the potency as IC50, to confirm whether it is an activator EC50). Blank columns are for the checker to fill.
Usage: python scripts/make_verification_sample.py
"""
import numpy as np
import pandas as pd

try:
    from common import DIRS
    R = DIRS["reports"]
except Exception:  # noqa: BLE001
    from pathlib import Path
    R = Path("reports")
SEED, N_POS, N_NEG, N_IC = 2026, 10, 3, 5
rng = np.random.default_rng(SEED)
c = pd.read_csv(R / "bindingdb_candidates.csv")
rows = []
for src, s in c.groupby("source"):
    pos = s[s["new_positive"]]
    picked = []
    if len(pos):
        buckets = {k: list(rng.permutation(g.index)) for k, g in pos.groupby("cluster")}
        order = list(rng.permutation(list(buckets)))
        while len(picked) < min(N_POS, len(pos)):
            for k in order:
                if buckets[k] and len(picked) < N_POS:
                    picked.append((buckets[k].pop(), "positive"))
    neg = s[s["inactive"]]
    picked += [(i, "inactive") for i in rng.permutation(neg.index)[:N_NEG]]
    ic = s[s["ic50_only_uM"].notna() & ~s["positive"]]
    picked += [(i, "ic50_only") for i in rng.permutation(ic.index)[:N_IC]]
    for i, kind in picked:
        r = c.loc[i]
        rows.append({"check_id": f"{src}-{len(rows) + 1}", "kind": kind, "source": src, "institution": r["institution"], "bindingdb_ligand_name": r["ligand_name"], "bindingdb_monomer_id": r["monomer_id"],
                     "bindingdb_entry_doi": r["entry_doi"], "bindingdb_smiles": r["smiles"], "bindingdb_target_name": r["target_name"],
                     "bindingdb_ec50_uM": r["ec50_uM"], "bindingdb_gt_uM": r["gt_uM"], "bindingdb_ic50_only_uM": r["ic50_only_uM"],
                     "found_in_source (yes/no)": "", "table_and_example_id": "", "structure_matches (yes/no/partial)": "", "source_ec50_value_and_unit": "", "value_matches (yes/no)": "",
                     "assay_type (patch_clamp/tl_flux/rb_flux/other)": "", "cell_line_and_channel": "", "direction (opener/blocker/unclear)": "", "verbatim_quote": "", "priority_family_ids": "", "notes": ""})
out = pd.DataFrame(rows)
out.to_csv(R / "verification_sample.csv", index=False)
print(out.groupby(["source", "kind"]).size().unstack(fill_value=0).to_string())
print(f"\n{len(out)} rows saved to reports/verification_sample.csv (seed {SEED}). Give this file and the checking brief to the AI model; send me its filled-in file.")
