"""SNAr descriptors by GFN2-xTB (tblite): for ArSO2R, truncate R to methyl; dE_sub = E(ArSMe) - E(ArSO2Me) (more negative = easier substitution, gas phase, relative only); LUMO energy (eV) of the sulfone."""
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from ase import Atoms
from ase.optimize import LBFGS
from tblite.ase import TBLite
from tblite.interface import Calculator
SULF = Chem.MolFromSmarts("[#6][SX4](=O)(=O)c(n)n")
def truncate_and_thioether(smi):
    m = Chem.MolFromSmiles(smi); hit = m.GetSubstructMatch(SULF)
    if not hit: return None
    c, s, o1, o2, ar = hit[0], hit[1], hit[2], hit[3], hit[4]
    rw = Chem.RWMol(m)
    # truncate sulfone R to methyl: remove the carbon neighbours of c beyond c itself
    nb = [n.GetIdx() for n in rw.GetAtomWithIdx(c).GetNeighbors() if n.GetIdx() != s]
    keep = {c}
    # fragment: delete everything attached via c except c
    to_del = set(); stack = list(nb)
    while stack:
        i = stack.pop()
        if i in to_del: continue
        to_del.add(i); stack += [n.GetIdx() for n in rw.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in (s, c) and n.GetIdx() not in to_del]
    for i in sorted(to_del, reverse=True): rw.RemoveAtom(i)
    sulf = Chem.MolToSmiles(rw.GetMol())
    # thioether: remove the two sulfonyl oxygens
    m2 = Chem.RWMol(Chem.MolFromSmiles(sulf)); h2 = m2.GetSubstructMatch(SULF)
    for i in sorted([h2[2], h2[3]], reverse=True): m2.RemoveAtom(i)
    mm = m2.GetMol(); Chem.SanitizeMol(mm)
    return sulf, Chem.MolToSmiles(mm)
def opt(smi, nconf=3, seed=7):
    m = Chem.AddHs(Chem.MolFromSmiles(smi)); cids = list(AllChem.EmbedMultipleConfs(m, numConfs=nconf, randomSeed=seed)); z = [a.GetAtomicNum() for a in m.GetAtoms()]; best = None
    for cid in cids:
        at = Atoms(numbers=z, positions=m.GetConformer(cid).GetPositions()); at.calc = TBLite(method="GFN2-xTB", verbosity=0)
        try: LBFGS(at, logfile=None).run(fmax=0.06, steps=300); e = at.get_potential_energy()
        except Exception: continue
        if best is None or e < best[0]: best = (e, at)
    return best
def lumo(at):
    c = Calculator("GFN2-xTB", at.get_atomic_numbers(), at.get_positions() / 0.529177210903); c.set("verbosity", 0)
    r = c.singlepoint(); e = np.array(r["orbital-energies"]) * 27.211386; occ = np.array(r["orbital-occupations"])
    return float(e[occ < 1e-3].min())
def descriptors(smi):
    t = truncate_and_thioether(smi)
    if t is None: return None
    sulf, thio = t; a, b = opt(sulf), opt(thio)
    if a is None or b is None: return None
    return dict(dE_sub=b[0] - a[0], lumo=lumo(a[1]), sulf_trunc=sulf)
if __name__ == "__main__":
    import sys
    for s in sys.argv[1:]: print(s, descriptors(s))
