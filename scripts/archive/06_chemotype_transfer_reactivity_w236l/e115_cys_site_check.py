#!/usr/bin/env python
"""
E115: where is Kv7.2 cysteine C242 (the S5 residue whose mutation reduces the NEM effect, Roche 2002) relative to the retigabine pocket (W236) and is it conserved across KCNQ1-5? Declared in docs/experiment_log.md BEFORE it is run. No lab, no model, descriptive only.
PART A (structures; files in DIRS['docking_receptors']): for each receptor PDB found (pore_7CR2_receptor.pdb, vsd_7CR1_receptor.pdb, and 7CR7/7CR0 variants if present) every CYS: chain, number, SG solvent-accessible fraction (Shrake-Rupley, probe 1.4 A, 92 points, no membrane, no ligand: lipid-facing helices will look exposed), distance of SG to the box centre of the matching docking box (pore box = retigabine centroid in 7CR2, E6; vsd box = ztz240 site in 7CR1), and distance of SG to the nearest heavy atom of TRP236. Validity check: residue 242 must be CYS and residue 236 must be TRP in the file, otherwise the numbering differs and the run stops.
PART B (sequences; needs internet, --no-net skips): UniProt O43526 (KCNQ2), P51787 (KCNQ1), O43525 (KCNQ3), P56696 (KCNQ4), Q9NR82 (KCNQ5); global alignment (Needleman-Wunsch, BLOSUM62 if Biopython is installed else +2/-1/-4) of each to KCNQ2; residue aligned to KCNQ2 C242 and a +-4 window. Validity check from Roche 2002: KCNQ2 residue 242 must be C and the KCNQ5 residue aligned to it must be V.
READINGS (fixed now; descriptive, nothing adopted): S1 (7CR2) distance C242 SG to the nearest TRP236 heavy atom: <= 10 A 'near the retigabine pocket', > 15 A 'far', otherwise 'intermediate'. S2 SG solvent-accessible fraction >= 0.10 'reachable (membrane ignored)', else 'buried'. S3 rank of C242 among all KCNQ2 cysteines (any chain, best of tetramer) by distance to the pore box centre (1 = nearest). S4 selectivity parallel to NEM (KCNQ2 yes; KCNQ1, KCNQ3 no): 'consistent' if the residue aligned to C242 is not C in both KCNQ1 and KCNQ3. These readings say where a cysteine is, not that any compound reacts with it.
Usage: python scripts\\e115_cys_site_check.py [--no-net] [--pdb PATH --box PATH ...]
"""
import argparse, json, sys, urllib.request
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
RAD = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8}
def parse(pdb):
    at = []
    for ln in Path(pdb).read_text().splitlines():
        if ln.startswith("ATOM"):
            el = ln[76:78].strip() or ln[12:16].strip()[0]
            if el in ("H", "D"): continue
            at.append(dict(name=ln[12:16].strip(), res=ln[17:20].strip(), chain=ln[21], num=int(ln[22:26]), xyz=np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]), el=el[0]))
    return at
def sasa(at, probe=1.4, n=92):
    pts = np.array([[np.cos(t) * np.sqrt(1 - z * z), np.sin(t) * np.sqrt(1 - z * z), z] for z, t in zip(np.linspace(-1 + 1 / n, 1 - 1 / n, n), (np.arange(n) * np.pi * (3 - np.sqrt(5))))])
    xyz = np.array([a["xyz"] for a in at]); r = np.array([RAD.get(a["el"], 1.7) for a in at]) + probe; tree = cKDTree(xyz); out = np.zeros(len(at))
    for i in range(len(at)):
        nb = [j for j in tree.query_ball_point(xyz[i], r[i] + r.max()) if j != i]; sp = xyz[i] + r[i] * pts; free = np.ones(n, bool)
        for j in nb: free &= np.linalg.norm(sp - xyz[j], axis=1) >= r[j]
        out[i] = 4 * np.pi * r[i] ** 2 * free.mean()
    return out
def partA(pdb, box):
    at = parse(pdb); idx242 = [a for a in at if a["num"] == 242 and a["name"] == "CA"]; idx236 = [a for a in at if a["num"] == 236 and a["name"] == "CA"]
    if not idx242 or idx242[0]["res"] != "CYS" or not idx236 or idx236[0]["res"] != "TRP": raise SystemExit(f"{pdb}: residue 242 is {idx242[0]['res'] if idx242 else 'absent'}, 236 is {idx236[0]['res'] if idx236 else 'absent'}; numbering differs - stop")
    sa = sasa(at); c = np.array(json.loads(Path(box).read_text())["center"]) if box else None; rows = []
    for k, a in enumerate(at):
        if a["res"] == "CYS" and a["name"] == "SG":
            w = [b["xyz"] for b in at if b["chain"] == a["chain"] and b["num"] == 236 and b["name"] not in ("N", "C", "O", "CA")]
            dw = min(np.linalg.norm(a["xyz"] - x) for x in w) if w else np.nan
            rows.append(dict(chain=a["chain"], num=a["num"], sasa_frac=sa[k] / (4 * np.pi * (RAD["S"] + 1.4) ** 2), d_box=float(np.linalg.norm(a["xyz"] - c)) if c is not None else np.nan, d_w236=float(dw)))
    return rows
def fasta(uid):
    t = urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{uid}.fasta", timeout=30).read().decode().splitlines()
    return "".join(t[1:])
def nw(a, b):
    try:
        from Bio.Align import PairwiseAligner, substitution_matrices
        al = PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.open_gap_score = -10; al.extend_gap_score = -0.5; al.mode = "global"; best = al.align(a, b)[0]
        m = {}
        for (s1, e1), (s2, e2) in zip(*(best.aligned() if callable(best.aligned) else best.aligned)):
            for k in range(e1 - s1): m[s1 + k] = s2 + k
        return m
    except ImportError:
        n, m_ = len(a), len(b); S = np.zeros((n + 1, m_ + 1)); T = np.zeros((n + 1, m_ + 1), int); S[:, 0] = -4 * np.arange(n + 1); S[0, :] = -4 * np.arange(m_ + 1); T[1:, 0] = 1; T[0, 1:] = 2
        for i in range(1, n + 1):
            for j in range(1, m_ + 1):
                c = [S[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1), S[i - 1, j] - 4, S[i, j - 1] - 4]; T[i, j] = int(np.argmax(c)); S[i, j] = max(c)
        i, j, mp = n, m_, {}
        while i > 0 or j > 0:
            t = T[i, j]
            if i > 0 and j > 0 and t == 0: mp[i - 1] = j - 1; i -= 1; j -= 1
            elif i > 0 and (t == 1 or j == 0): i -= 1
            else: j -= 1
        return mp
def partB():
    ids = {"KCNQ1": "P51787", "KCNQ2": "O43526", "KCNQ3": "O43525", "KCNQ4": "P56696", "KCNQ5": "Q9NR82"}; seq = {k: fasta(v) for k, v in ids.items()}; q2 = seq["KCNQ2"]
    print(f"KCNQ2 residue 242 = {q2[241]} (window {q2[237:247]})"); out = {}
    for k in ids:
        if k == "KCNQ2": continue
        m = nw(q2, seq[k]); j = m.get(241)
        out[k] = (seq[k][j], j + 1, seq[k][max(0, j - 4):j + 5]) if j is not None else (None, None, None)
        print(f"  {k}: aligned residue {out[k][0]} (number {out[k][1]}), window {out[k][2]}")
    return q2[241], out
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--no-net", action="store_true"); ap.add_argument("--pdb", nargs="*"); ap.add_argument("--box", nargs="*"); a = ap.parse_args()
    if a.pdb: jobs = list(zip(a.pdb, a.box or [None] * len(a.pdb)))
    else:
        from common import DIRS
        R = DIRS["docking_receptors"]; jobs = [(R / f"{s}_receptor.pdb", R / f"{s}_box.json") for s in ("pore_7CR2", "vsd_7CR1", "pore_7CR7", "pore_7CR0") if (R / f"{s}_receptor.pdb").exists()]
    res = {}
    for pdb, box in jobs:
        rows = partA(pdb, box if box and Path(box).exists() else None); res[Path(pdb).name] = rows
        print(f"\n== {Path(pdb).name}: {len(rows)} cysteine SG atoms (all chains)")
        for r in sorted(rows, key=lambda r: (r["d_box"] if not np.isnan(r["d_box"]) else 0)):
            if r["num"] == 242 or r is sorted(rows, key=lambda r: r["d_box"])[0]: print(f"  chain {r['chain']} C{r['num']}: SG SASA fraction {r['sasa_frac']:.2f}, distance to box centre {r['d_box']:.1f} A, to TRP236 {r['d_w236']:.1f} A")
        c242 = [r for r in rows if r["num"] == 242]
        if c242:
            best = min(c242, key=lambda r: r["d_w236"]); rank = 1 + sum(1 for r in rows if r["num"] != 242 and r["d_box"] < min(x["d_box"] for x in c242))
            print(f"  S1 C242-TRP236 distance {best['d_w236']:.1f} A: " + ("NEAR the retigabine pocket" if best["d_w236"] <= 10 else "FAR" if best["d_w236"] > 15 else "intermediate"))
            print(f"  S2 C242 SG SASA fraction {max(r['sasa_frac'] for r in c242):.2f}: " + ("reachable (membrane ignored)" if max(r['sasa_frac'] for r in c242) >= 0.10 else "buried"))
            print(f"  S3 rank of C242 by distance to box centre among all cysteine SG atoms: {rank} of {len(rows)}")
    if not a.no_net:
        c, out = partB(); valid = c == "C" and out["KCNQ5"][0] == "V"; print("VALIDITY (KCNQ2 C242, KCNQ5 V): ", "OK" if valid else "FAILED")
        print("S4 selectivity parallel to NEM:", "consistent (KCNQ1 and KCNQ3 are not C at the aligned position)" if out["KCNQ1"][0] != "C" and out["KCNQ3"][0] != "C" else "not consistent")
    Path("reports").mkdir(exist_ok=True); Path("reports/e115_cys_site_check.json").write_text(json.dumps(res, default=float, indent=1))
if __name__ == "__main__": main()
