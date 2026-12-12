import pathlib,json
from rdkit import Chem
from meeko import MoleculePreparation,PDBQTWriterLegacy

def read(p):return json.loads(pathlib.Path(p).read_text())

def dump(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.partial');t.write_text(json.dumps(x,indent=2,allow_nan=False,default=str));t.replace(p)

def canonical_from_native(m):
 m=Chem.Mol(m);Chem.SanitizeMol(m)
 assert len(Chem.GetMolFrags(m))==1,'disconnected'
 assert not any(a.GetNumRadicalElectrons() for a in m.GetAtoms()),'radical'
 Chem.RemoveStereochemistry(m);Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True);Chem.AssignStereochemistry(m,cleanIt=True,force=True)
 unspecified=[dict(center=int(i.centeredOn),type=str(i.type)) for i in Chem.FindPotentialStereo(m) if str(i.specified)!='Specified']
 return m,Chem.MolToSmiles(m,isomericSmiles=True),unspecified

def pdbqt(m,p):
 prep=MoleculePreparation(rigid_macrocycles=True);setups=prep.prepare(Chem.Mol(m));assert len(setups)==1
 text,ok,error=PDBQTWriterLegacy.write_string(setups[0],add_index_map=True);assert ok,error;p.write_text(text);assert p.stat().st_size>0
