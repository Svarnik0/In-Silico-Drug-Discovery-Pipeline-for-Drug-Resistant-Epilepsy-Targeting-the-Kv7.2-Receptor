import csv, io, re
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.inchi import MolToInchiKey
A="/mnt/user-data/attachments/87943eec-0544-5b91-8cfe-49865c25faa9/"
out=[]
def add(source,comp,label,val,struct,smi):
    m=Chem.MolFromSmiles(smi)
    assert m is not None,(source,comp,smi)
    out.append(dict(source=source,compound=comp,label=label,value_printed=val,structure_source=struct,smiles=Chem.MolToSmiles(m),formula=CalcMolFormula(m),inchikey=MolToInchiKey(m)))
# ---- Bock 2019 (Table 2 and 3); rule: A = EC50 <= 10 uM, I = '> 10 uM' as printed
S2={"4FBn":"Cc1ccc(F)cc1","Bn":"Cc1ccccc1","34FBn":"Cc1ccc(F)c(F)c1","CF3Bn":"Cc1ccc(C(F)(F)F)cc1","SF5Bn":"Cc1ccc(S(F)(F)(F)(F)F)cc1","CyM":"CC1CCCCC1","iBu":"CC(C)C","cPrM":"CC1CC1","cBuM":"CC1CCC1","PyM":"Cc1ccccn1","PipEt":"CCN1CCCCC1","DMBn":"Cc1cc(OC)cc(OC)c1","THPM":"CC1CCCCO1","DioxM":"CC1OCCO1"}
R1={"NH2":"N","pyr":"N1CCCC1","mor":"N1CCOCC1","NHMe":"NC","Me":"C"}
R3={"OEt":"OCC","Bu":"CCCC","iBu":"CC(C)C","34F2Ph":"c1ccc(F)c(F)c1","35F2Bn":"Cc1cc(F)cc(F)c1","35DMBn":"Cc1cc(OC)cc(OC)c1","35F2PhEt":"CCc1cc(F)cc(F)c1"}
def bock(r1,r2,r3,s_ox=""):
    return f"O=C({R3[r3]})Nc8ccc(S{s_ox}{S2[r2]})nc8{R1[r1]}"
T2=[(36,"NH2","4FBn","OEt",1.279),(37,"NH2","4FBn","Bu",2.134),(38,"NH2","4FBn","iBu",4.544),(39,"NH2","4FBn","34F2Ph",0.260),(40,"NH2","4FBn","35F2Bn",0.066),(41,"NH2","Bn","OEt",1.746),(42,"NH2","34FBn","OEt",0.771),(43,"NH2","CF3Bn","OEt",0.237),(44,"NH2","SF5Bn","OEt",0.240),(45,"NH2","CyM","Bu",1.320),(46,"pyr","CyM","35DMBn",0.021),(47,"pyr","iBu","35DMBn",0.0245),(48,"pyr","iBu","35F2PhEt",0.0014),(49,"NH2","cPrM","35F2PhEt",0.515),(50,"NH2","cBuM","35F2Bn",0.021),(51,"NH2","PyM","OEt",None),(52,"NH2","PipEt","OEt",None),(53,"NH2","DMBn","OEt",None),(55,"mor","4FBn","OEt",0.109),(56,"mor","4FBn","35F2Bn",0.0009),(57,"NH2","THPM","35F2Bn",1.348),(58,"mor","DioxM","35F2Bn",0.122),(59,"NHMe","Bn","35F2Bn",0.015),(60,"Me","4FBn","OEt",0.269)]
SRC="BOCK2019_CMC14_952"
for n,a,b,c,e in T2:
    add(SRC,str(n),"A" if e is not None else "I",f"EC50 {e} uM" if e is not None else "EC50 > 10 uM (Table 2)","R-group table (Table 2); no HRMS in main text (SI not supplied)",bock(a,b,c))
add(SRC,"64","A","EC50 0.447 uM","Scheme 3 + Table 2","O=C(OCC)Nc8cc(C)c(SCc1ccc(F)cc1)nc8N")
add(SRC,"65","I","EC50 > 10 uM","Scheme 4 + Table 2","O=C(OCC)Nc8cc(Br)c(SCc1ccc(F)cc1)nc8N")
add(SRC,"69","A","EC50 1.024 uM","Scheme 5 + Table 2","CCOC(=O)Nc1cnc(SCc2ccc(F)cc2)nc1N")
add(SRC,"77","A","EC50 0.166 uM","Scheme 6 + Table 2","CCOC(=O)Nc1ccc(SCc2ccc(F)cc2)cc1N")
T3=[(78,"4FBn","OEt","(=O)"),(79,"Bn","OEt","(=O)"),(80,"34FBn","OEt","(=O)"),(81,"CF3Bn","OEt","(=O)"),(82,"4FBn","Bu","(=O)"),(83,"DMBn","OEt","(=O)"),(85,"4FBn","34F2Ph","(=O)"),(86,"4FBn","35F2Bn","(=O)"),(89,"4FBn","OEt","(=O)(=O)"),(90,"Bn","OEt","(=O)(=O)"),(91,"34FBn","OEt","(=O)(=O)"),(92,"CF3Bn","OEt","(=O)(=O)")]
for n,b,c,ox in T3:
    smi=f"O=C({R3[c]})Nc8ccc(S{ox}{S2[b]})nc8N"
    add(SRC,str(n),"I","EC50 > 10 uM (Table 3)","R-group table (Table 3; oxidation state from the table caption)",smi)
add(SRC,"87","I","EC50 > 10 uM (Table 3)","Scheme 7 (sulfoxide of 60)","O=C(OCC)Nc8ccc(S(=O)Cc1ccc(F)cc1)nc8C")
add(SRC,"88","I","EC50 > 10 uM (Table 3)","Scheme 7 (sulfoxide of 64)","O=C(OCC)Nc8cc(C)c(S(=O)Cc1ccc(F)cc1)nc8N")
add(SRC,"95","I","EC50 > 10 uM (Table 3)","Scheme 8 (sulfoximine of 36)","O=C(OCC)Nc8ccc(S(=N)(=O)Cc1ccc(F)cc1)nc8N")
# ---- Yang 2018 BMCL: Rb flow EC50, all <= 10 uM
Z="CC(C)(C)CC(=O)Nc1c(C)cc(cc1C)"
Y={"1":("N1CCc2sccc2C1",0.02),"2":("N1CCc2sc(C(F)(F)F)cc2C1",0.12),"3":("N1CCc2sc(C#N)cc2C1",0.29),"4":("N1CCc2scc(C)c2C1",0.30),"5":("N1CCc2ccsc2C1",0.02),"6":("N1CCc2cc(F)sc2C1",2.93),"7":("N1CCc2cc(C)sc2C1",0.03),"8":("N1CCn2cccc2C1",0.034),"9":("N1CCCCc2cc(F)ccc21",0.25),"10":("N1CCCCc2cc(Cl)ccc21",0.14),"11":("N1CCCCc2cc(Br)ccc21",1.08),"12":("N1CCCCc2cc(C)ccc21",0.04)}
for k,(a,e) in Y.items():
    add("YANG2018_BMCL28_3004",k,"A",f"EC50 {e} uM (Rb flow)","Table 1 drawings + Scheme 1 (no HRMS in main text)",Z+a)
# ---- patch-clamp SI csv: HN37 and Ostacolo
def num(s):
    s=s.replace("\xb1","+-").replace("�","+-")
    m=re.match(r"\s*(-?[0-9.]+)",s)
    return float(m.group(1)) if m else None
def rows(path,enc="latin-1"):
    with open(path,encoding=enc,newline="") as f:
        return list(csv.reader(f))
H=rows(A+"7110d117-jm0c02252_si_002.csv","gbk")
for r in H[1:]:
    if len(r)<4 or not r[1].strip(): continue
    name,smi=r[0].strip(),r[1].strip()
    dv,ii=num(r[2]) if r[2].strip()!="NA" else None, num(r[3])
    if ii is None: continue
    if dv is not None and dv<=-15 and ii>=1.2: lab="A"
    elif (dv is None or dv>=-5) and ii<1.5: lab="I"
    else: lab="X"
    add("HN37_JMC64_5816",name,lab,f"dV1/2 {r[2].split("\u00b1")[0] if r[2] else ''} mV; I/I0 {ii} (KCNQ2, 10 uM)","SI csv SMILES",smi)
O=rows(A+"fccbcbef-jm9b00796_si_003.csv","cp1252")
for r in O[1:]:
    if len(r)<4 or not r[1].strip(): continue
    name,smi=r[0].strip(),r[1].strip()
    ii=num(r[2]); ec=[num(x) for x in r[4:8] if x.strip()]
    ec72=[num(r[4]),num(r[5])] if len(r)>5 else []
    ec72=[x for x in ec72 if x is not None]
    if (ec72 and min(ec72)<=10) or (ii is not None and ii>=2.0): lab="A"
    elif ii is not None and ii<=1.2: lab="I"
    else: lab="X"
    add("OSTACOLO2020_JMC63_163",name,lab,f"I/I -40 mV {ii} (10 uM)"+(f"; EC50 Kv7.2 {r[4]} uM" if ec72 else ""),"SI csv SMILES",smi)
with open("e167_new_paper_compounds_2.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
import collections
c=collections.Counter((o["source"],o["label"]) for o in out)
for k in sorted(c): print(k,c[k])
print(len(out))
for o in out:
    if o["source"] in("HN37_JMC64_5816",) : print(o["compound"],o["label"],o["value_printed"])
