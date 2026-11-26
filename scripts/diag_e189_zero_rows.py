"""Why did E188 report 0 new rows for LOCKED_Zhimeng2022?  Run from the project root:  python scripts\\diag_e189_zero_rows.py
For each label-A row of reports\\e189_zhimeng_us11365181_rows.csv: does chem_utils.standardize accept it, and which other csv in reports\\ already holds the same structure (InChIKey block 1)?
Reads only; writes nothing."""
import sys, glob
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chem_utils import standardize
R = Path("reports")
z = pd.read_csv(R / "e189_zhimeng_us11365181_rows.csv", dtype=str, keep_default_na=False)
print("columns:", list(z.columns), "| rows:", len(z), "| label A:", int((z["label"] == "A").sum()))
want = {}
for _, r in z[z["label"] == "A"].iterrows():
    m = standardize(r["smiles"])
    ik = MolToInchiKey(m)[:14] if m is not None else None
    want[r["compound"]] = ik
    print(r["compound"], "standardize ->", "None (REJECTED)" if m is None else "ok", ik)
hits = {k: [] for k in want}
for f in glob.glob(str(R / "*.csv")):
    if Path(f).name.startswith(("e189", "e188", "all_extractions")):
        continue
    try:
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
    except Exception:
        continue
    col = next((c for c in d.columns if c.lower() in ("smiles", "smiles_std")), None)
    if col is None:
        continue
    iks = set()
    for s in d[col]:
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            iks.add(MolToInchiKey(m)[:14])
    for k, ik in want.items():
        if ik in iks:
            hits[k].append(Path(f).name)
for k, v in hits.items():
    print(k, "also in:", v if v else "-")
