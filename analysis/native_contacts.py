"""Explicitly scoped illustrative contacts, not experimental binding evidence.

Carbon--carbon proximity is a distance label, not a hydrophobic interaction.
Only ligand-donor -> receptor-acceptor has a constructed-H angle check; the
reverse direction is a polar proximity because receptor H is not reconstructed.
"""
from pathlib import Path
import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures

ACCEPTORS={'ASP':['OD1','OD2'],'GLU':['OE1','OE2'],'ASN':['OD1'],'GLN':['OE1'],'SER':['OG'],'THR':['OG1'],'TYR':['OH']}
DONORS={'LYS':['NZ'],'ARG':['NE','NH1','NH2'],'ASN':['ND2'],'GLN':['NE2'],'SER':['OG'],'THR':['OG1'],'TYR':['OH'],'TRP':['NE1']}
ORDER={'putative_H_bond':0,'polar_contact':1,'carbon_carbon_proximity':2}

def receptor_atoms(path):
    atoms=[]
    for line in Path(path).read_text().splitlines():
        if not line.startswith(('ATOM  ','HETATM')) or line[16:17] not in [' ','A']:continue
        element=line[76:78].strip() or line[12:16].strip()[0]
        if element in ['H','D']:continue
        atoms.append(dict(xyz=[float(line[30:38]),float(line[38:46]),float(line[46:54])],element=element,
            name=line[12:16].strip(),resname=line[17:20].strip(),chain=line[21:22],resid=line[22:27].strip()))
    return atoms

def contacts(original,protein):
    m=Chem.Mol(original);Chem.SanitizeMol(m);Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True);Chem.AssignStereochemistry(m,cleanIt=True,force=True)
    h=Chem.AddHs(m,addCoords=True);x=m.GetConformer().GetPositions();hx=h.GetConformer().GetPositions()
    assert np.array_equal(x,hx[:len(x)])
    factory=ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir)/'BaseFeatures.fdef'))
    features=factory.GetFeaturesForMol(m)
    ld={i for f in features if f.GetFamily()=='Donor' for i in f.GetAtomIds()}
    la={i for f in features if f.GetFamily()=='Acceptor' for i in f.GetAtomIds()}
    px=np.asarray([a['xyz'] for a in protein]);out=[]
    if not len(px):return []
    for i,atom in enumerate(m.GetAtoms()):
        distances=np.linalg.norm(px-x[i],axis=1)
        for j in np.flatnonzero(distances<=4):
            a=protein[j];accept=a['name'] in ['O','OXT'] or a['name'] in ACCEPTORS.get(a['resname'],[])
            donor=(a['name']=='N' and a['resname']!='PRO') or a['name'] in DONORS.get(a['resname'],[])
            kind=None;angle=None;ha=None
            if i in ld and accept and distances[j]<=3.5:
                accepted=[]
                for nb in h.GetAtomWithIdx(i).GetNeighbors():
                    if nb.GetAtomicNum()!=1:continue
                    u=x[i]-hx[nb.GetIdx()];v=px[j]-hx[nb.GetIdx()]
                    value=float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v)),np.dot(u,v))))
                    if value>=120 and np.linalg.norm(v)<=2.6:accepted.append((value,float(np.linalg.norm(v))))
                if accepted:kind='putative_H_bond';angle,ha=max(accepted)
            if kind is None and distances[j]<=3.5 and ((i in ld and accept) or (i in la and donor)):kind='polar_contact'
            if kind is None and atom.GetAtomicNum()==6 and a['element']=='C':kind='carbon_carbon_proximity'
            if kind:out.append(dict(ligand_atom=i,protein_atom=int(j),residue=a['resname']+a['resid']+':'+a['chain'],
                protein_atom_name=a['name'],type=kind,distance_A=float(distances[j]),DHA_angle_degrees=angle,H_A_distance_A=ha))
    return sorted(out,key=lambda r:(ORDER[r['type']],r['distance_A']))

def displayed_contacts(rows):
    selected=[];seen=set()
    for row in rows:
        if row['residue'] not in seen:selected.append(row);seen.add(row['residue'])
        if len(selected)==3:break
    return selected
