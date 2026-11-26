"""E81: build the Musella 2022 (J Med Chem 65:11340) retigabine-analogue set from Tables 1 and 2 (flux slope at 10 uM). Structures from the printed R-group tables and the experimental names."""
import csv
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator as G
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
ACY = {"hept": "CCCCCCC(=O)", "oct": "CCCCCCCC(=O)", "dec": "CCCCCCCCCC(=O)", "dodec": "CCCCCCCCCCCC(=O)", "dmb": "CC(C)(C)CC(=O)", "cPr": "C1CC1C(=O)",
       "chp": "C1CCCCC1CCC(=O)", "meo": "COCCOCC(=O)", "ac": "CC(=O)"}
CF3B = "c2ccc(C(F)(F)F)cc2"
def t1(acy, r2, r3):  # ring: C1 acylamino, C2 R2, C4 N-R3
    return f"{ACY[acy]}Nc1ccc(N{r3})cc1{r2}"
B = lambda ar: f"C{ar}"
rows = []  # (compound, slope, smiles, description)
rows += [
 ("13", 0.0443, t1("hept", "N", B(CF3B)), "R1 heptanoyl"), ("14", 0.0563, t1("oct", "N", B(CF3B)), "R1 octanoyl"),
 ("15", 0.0261, t1("dec", "N", B(CF3B)), "R1 decanoyl"), ("16", 0.0084, t1("dodec", "N", B(CF3B)), "R1 dodecanoyl"),
 ("17", 0.0512, t1("dmb", "N", B(CF3B)), "R1 3,3-dimethylbutanoyl"), ("18", 0.0346, t1("cPr", "N", B(CF3B)), "R1 cyclopropanecarbonyl"),
 ("19", 0.0452, t1("chp", "N", B(CF3B)), "R1 3-cyclohexylpropanoyl"), ("20", 0.0062, t1("meo", "N", B(CF3B)), "R1 methoxyethoxyacetyl"),
 ("71", 0.0066, "CCCCCCNC(=O)c1ccc(NCc2ccc(C(F)(F)F)cc2)cc1N", "inverted amide, N-hexyl benzamide"),
 ("2", 0.0326, "CCCCCCC(=O)Nc1ccc(NCc2ccc(C(F)(F)F)cc2)cc1", "R2 = H"),
 ("23", 0.0772, "CC(C)(C)CC(=O)Nc1ccc(NCc2ccc(C(F)(F)F)cc2)cc1N1CCCC1", "R2 pyrrolidinyl"),
 ("24", 0.0591, "CC(C)(C)CC(=O)Nc1ccc(NCc2ccc(C(F)(F)F)cc2)cc1N1CCCCC1", "R2 piperidinyl"),
 ("41", 0.0476, t1("hept", "N", "Cc2ccccc2"), "R3 benzyl"), ("42", 0.0098, t1("hept", "N", "CCc2ccc(F)cc2"), "R3 4-F-phenethyl"),
 ("43", 0.0534, t1("dmb", "N", "Cc2c(F)cccc2F"), "R3 2,6-F2-benzyl, R1 dimethylbutanoyl"), ("47", 0.0071, t1("hept", "N", "Cc2ccccn2"), "R3 2-pyridylmethyl"),
 ("51", 0.0063, t1("hept", "N", "Cc2ccncc2"), "R3 4-pyridylmethyl"), ("52", 0.0448, t1("hept", "N", "Cc2ccccc2F"), "R3 2-F-benzyl"),
 ("57", 0.0068, t1("hept", "N", "Cc2ccc(O)cc2"), "R3 4-hydroxybenzyl"),
 ("25", 0.0637, f"{ACY['hept']}Nc1ccc(N(C)Cc2ccc(C(F)(F)F)cc2)cc1N", "T2 X = N-methyl"), ("26", 0.0721, f"{ACY['dmb']}Nc1ccc(N(C)Cc2ccc(C(F)(F)F)cc2)cc1N", "T2 X = N-methyl, dimethylbutanoyl"),
 ("27", 0.0363, f"{ACY['hept']}Nc1ccc(N(CCC)Cc2ccc(C(F)(F)F)cc2)cc1N", "T2 X = N-propyl (experimental name; table drawing shows ethyl)"),
 ("28", 0.0138, f"{ACY['hept']}Nc1ccc(N(C(C)=O)Cc2ccc(C(F)(F)F)cc2)cc1N", "T2 X = N-acetyl"),
 ("31", 0.0057, f"{ACY['hept']}Nc1ccc(OCc2ccc(C(F)(F)F)cc2)cc1N", "T2 X = O"),
 ("59", 0.0345, f"{ACY['hept']}Nc1ccc(NCc2ccc(C(F)(F)F)cc2)c(F)c1N", "T2 R2 = F"), ("60", 0.0594, f"{ACY['dmb']}Nc1ccc(NCc2ccc(C(F)(F)F)cc2)c(F)c1N", "T2 R2 = F, dimethylbutanoyl"),
 ("67", 0.0087, f"{ACY['hept']}Nc1ccc(CCc2ccc(C(F)(F)F)cc2)cc1N", "T2 X = CH2"), ("68", 0.0073, f"{ACY['dmb']}Nc1ccc(CCc2ccc(C(F)(F)F)cc2)cc1N", "T2 X = CH2, dimethylbutanoyl"),
]
# label rule (declared in E81, set after reading the tables): ACTIVE slope >= 0.030; INACTIVE slope <= 0.0100; between = excluded (15 0.0261, 28 0.0138); RET 0.0270 excluded (reference, a dev positive)
def lab(v): return "A" if v >= 0.030 else ("I" if v <= 0.0100 else "X")
w = csv.writer(open("e81_musella_compounds.csv", "w", newline=""))
w.writerow(["source", "compound", "label", "value_printed", "structure_source", "smiles", "formula", "inchikey"])
ms, lg, kept = [], [], []
for c, v, s, d in rows:
    m = Chem.MolFromSmiles(s); assert m, c
    l = lab(v); ms.append(m); lg.append(f"{c} {l} {v}")
    w.writerow(["MUSELLA2022", c, l, f"slope {v} at 10 uM", f"R-group table + experimental name ({d})", Chem.MolToSmiles(m), CalcMolFormula(m), Chem.MolToInchiKey(m)])
    kept.append(l)
Draw.MolsToGridImage(ms, molsPerRow=5, subImgSize=(300, 220), legends=lg).save("e81_musella_structure_check.png")
print(len(rows), "A", kept.count("A"), "I", kept.count("I"), "excluded", kept.count("X"))
