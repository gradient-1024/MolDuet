"""Conservative native tetrahedral/EZ agreement and conflict certificates.

Uses original coordinates, all constitutional graph maps, and independent
label-order and geometric-orientation witnesses. No stereoisomer enumeration,
embedding, optimization or docking. Unsupported classes prevent S, not a
supported D witness. delta is a coordinate stress-test bound in Angstrom,
not a calibrated physical uncertainty. Each supported double-bond witness needs
its own explicit-heavy-neighbour planarity evidence at the frozen 0.25 A cutoff;
unassessable units are dropped without being called stereochemical conflicts.
"""
import itertools
import numpy as np
from rdkit import Chem
from native_cumulene import has_unsupported_cumulene
from native_geometry import evaluate_planarity
SUPPORTED=SUP={'Atom_Tetrahedral','Bond_Double'}
MAP_LIMIT=1048576
def fresh(raw):
 m=Chem.Mol(raw);Chem.SanitizeMol(m);Chem.RemoveStereochemistry(m)
 Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
 Chem.AssignStereochemistry(m,cleanIt=True,force=True)
 return m

def descriptors(m):
 return {(str(s.type),int(s.centeredOn)):(str(s.specified),str(s.descriptor)) for s in Chem.FindPotentialStereo(m)}

def atom_signature(a):
 return (a.GetAtomicNum(),a.GetFormalCharge(),a.GetIsotope(),a.GetIsAromatic(),a.GetTotalNumHs(),a.GetNumRadicalElectrons())

def tetra_value(m,centre,neighbours,xyz):
 if len(neighbours)==3: v=xyz[list(neighbours)]-xyz[centre]
 elif len(neighbours)==4:v=xyz[list(neighbours[:3])]-xyz[neighbours[3]]
 else:return None
 den=float(np.prod(np.linalg.norm(v,axis=1)))
 return float(np.linalg.det(v)/den) if den>1e-15 else None

def double_value(x,u,v,i,j):
 axis=x[v]-x[u];n=np.linalg.norm(axis)
 if n<1e-12:return None
 axis=axis/n;a=x[i]-x[u];b=x[j]-x[v]
 a=a-np.dot(a,axis)*axis;b=b-np.dot(b,axis)*axis
 den=np.linalg.norm(a)*np.linalg.norm(b)
 return float(np.dot(a,b)/den) if den>1e-15 else None

def local_compare(a,b,da,db,mapping=None):
 mapping=tuple(range(a.GetNumAtoms())) if mapping is None else mapping
 xa=a.GetConformer().GetPositions();xb=b.GetConformer().GetPositions()
 compared=[];conflicts=[];margins=[]
 for (typ,j),(status,desc) in da.items():
  if status!='Specified' or typ not in SUPPORTED:continue
  if typ=='Atom_Tetrahedral':
   k=mapping[j]
   if db.get((typ,k),('Unspecified',))[0]!='Specified':continue
   na=tuple(sorted(v.GetIdx() for v in a.GetAtomWithIdx(j).GetNeighbors()))
   nb=tuple(mapping[v] for v in na)
   va=tetra_value(a,j,na,xa);vb=tetra_value(b,k,nb,xb)
  else:
   bo=a.GetBondWithIdx(j);u=bo.GetBeginAtomIdx();v=bo.GetEndAtomIdx()
   bb=b.GetBondBetweenAtoms(mapping[u],mapping[v])
   if bb is None or db.get((typ,bb.GetIdx()),('Unspecified',))[0]!='Specified':continue
   nu=sorted(t.GetIdx() for t in a.GetAtomWithIdx(u).GetNeighbors() if t.GetIdx()!=v)
   nv=sorted(t.GetIdx() for t in a.GetAtomWithIdx(v).GetNeighbors() if t.GetIdx()!=u)
   if not nu or not nv:continue
   i,k=nu[0],nv[0]
   va=double_value(xa,u,v,i,k);vb=double_value(xb,mapping[u],mapping[v],mapping[i],mapping[k])
  if va is None or vb is None or abs(va)<1e-12 or abs(vb)<1e-12:continue
  key=f'{typ}:{j}';compared.append(key);margins.append([key,min(abs(va),abs(vb))])
  if va*vb<0:conflicts.append(key)
 return dict(compared=compared,conflicts=conflicts,margins=margins)
def parity(order):
 return -1 if sum(order[i]>order[j] for i in range(len(order)) for j in range(i+1,len(order)))%2 else 1

def tag_compare(a,b,da,db,mp=None):
 mp=tuple(range(a.GetNumAtoms())) if mp is None else mp
 conflicts=[];compared=[]
 tags={Chem.ChiralType.CHI_TETRAHEDRAL_CW:1,Chem.ChiralType.CHI_TETRAHEDRAL_CCW:-1}
 bondtags={Chem.BondStereo.STEREOCIS:1,Chem.BondStereo.STEREOZ:1,Chem.BondStereo.STEREOTRANS:-1,Chem.BondStereo.STEREOE:-1}
 for (typ,j),status in da.items():
  if status[0]!='Specified' or typ not in SUPPORTED:continue
  if typ=='Atom_Tetrahedral':
   k=mp[j]
   if db.get((typ,k),('Unspecified',))[0]!='Specified':continue
   aa=a.GetAtomWithIdx(j);bb=b.GetAtomWithIdx(k);ta=tags.get(aa.GetChiralTag());tb=tags.get(bb.GetChiralTag())
   if ta is None or tb is None:continue
   na=[mp[x.GetIdx()] for x in aa.GetNeighbors()];nb=[x.GetIdx() for x in bb.GetNeighbors()]
   if set(na)!=set(nb):continue
   perm=[nb.index(x) for x in na];same=ta==tb*parity(perm)
  else:
   ba=a.GetBondWithIdx(j);u,v=ba.GetBeginAtomIdx(),ba.GetEndAtomIdx();bb=b.GetBondBetweenAtoms(mp[u],mp[v])
   if bb is None or db.get((typ,bb.GetIdx()),('Unspecified',))[0]!='Specified':continue
   ta=bondtags.get(ba.GetStereo());tb=bondtags.get(bb.GetStereo());sa=list(ba.GetStereoAtoms());sb=list(bb.GetStereoAtoms())
   if ta is None or tb is None or len(sa)!=2 or len(sb)!=2:continue
   if bb.GetBeginAtomIdx()!=mp[u]:sb=sb[::-1]
   inv=sum(mp[x]!=y for x,y in zip(sa,sb));same=ta==tb*((-1)**inv)
  key=f'{typ}:{j}';compared.append(key)
  if not same:conflicts.append(key)
 return dict(compared=compared,conflicts=conflicts)
def all_maps(a,b):
 aa=Chem.Mol(a);bb=Chem.Mol(b);Chem.RemoveStereochemistry(aa);Chem.RemoveStereochemistry(bb)
 if aa.GetNumAtoms()==0 or aa.GetNumAtoms()!=bb.GetNumAtoms() or aa.GetNumBonds()!=bb.GetNumBonds():
  raise ValueError('Constitutional graph mismatch: equal nonempty atom and bond counts are required.')
 if len(Chem.GetMolFrags(aa))!=1 or len(Chem.GetMolFrags(bb))!=1:
  raise ValueError('Constitutional graph comparison requires single connected molecules.')
 ms=bb.GetSubstructMatches(aa,uniquify=False,useChirality=False,maxMatches=MAP_LIMIT)
 if len(ms)>=MAP_LIMIT:raise ValueError('Graph isomorphism enumeration hit cap; refuse an incomplete mapping set.')
 def exact(mp):
  if len(mp)!=aa.GetNumAtoms() or set(mp)!=set(range(bb.GetNumAtoms())):return False
  if not all(atom_signature(aa.GetAtomWithIdx(i))==atom_signature(bb.GetAtomWithIdx(j)) for i,j in enumerate(mp)):return False
  for bond in aa.GetBonds():
   other=bb.GetBondBetweenAtoms(mp[bond.GetBeginAtomIdx()],mp[bond.GetEndAtomIdx()])
   if other is None or (bond.GetBondType(),bond.GetIsAromatic())!=(other.GetBondType(),other.GetIsAromatic()):return False
  return True
 valid=[mp for mp in ms if exact(mp)]
 if not valid:raise ValueError('No complete constitutional graph isomorphism.')
 return valid

def mapped_potential_counts(ms,ds,mappings):
 """Smallest joint potential-unit union under one complete constitutional map.

 B atom/bond units are pulled back into A before taking a union. All legal maps
 are considered; the vector (total supported units, tetra units, double units)
 is minimized lexicographically. This is symmetric in A/B and invariant to
 renumbering; no independently chosen map is mixed across units. Unsupported
 classes remain outside these two reported complexity counts, as before.
 """
 a,b=ms;left={key for key in ds[0] if key[0] in SUP};vectors=[]
 for mp in mappings:
  inv={j:i for i,j in enumerate(mp)};right=set()
  for typ,j in ds[1]:
   if typ=='Atom_Tetrahedral':right.add((typ,inv[j]))
   elif typ=='Bond_Double':
    bond=b.GetBondWithIdx(j)
    other=a.GetBondBetweenAtoms(inv[bond.GetBeginAtomIdx()],inv[bond.GetEndAtomIdx()])
    assert other is not None
    right.add((typ,other.GetIdx()))
  both=left|right
  nt=sum(t=='Atom_Tetrahedral' for t,j in both);nd=sum(t=='Bond_Double' for t,j in both)
  vectors.append((nt+nd,nt,nd))
 if not vectors:raise ValueError('Potential complexity requires a complete constitutional map.')
 _,nt,nd=min(vectors)
 return nt,nd

def det_bound(v,delta):
 e=2*delta
 return float(e*sum(np.linalg.norm(np.cross(v[i],v[j])) for i,j in [(0,1),(0,2),(1,2)])+e*e*sum(np.linalg.norm(x) for x in v)+e**3)

def geometry_constraints(m,record,delta):
 x=m.GetConformer().GetPositions();ds=descriptors(m);dropped={};stats=[]
 tags={Chem.ChiralType.CHI_TETRAHEDRAL_CW:-1,Chem.ChiralType.CHI_TETRAHEDRAL_CCW:1}
 btags={Chem.BondStereo.STEREOCIS:1,Chem.BondStereo.STEREOZ:1,Chem.BondStereo.STEREOTRANS:-1,Chem.BondStereo.STEREOE:-1}
 for key,(status,_) in ds.items():
  typ,j=key
  if typ not in SUP or status!='Specified':continue
  reason=[];details={}
  if typ=='Atom_Tetrahedral':
   atom=m.GetAtomWithIdx(j);nb=[q.GetIdx() for q in atom.GetNeighbors()]
   if len(nb) not in (3,4):reason.append('unsupported_tetrahedral_degree')
   else:
    vec=x[nb]-x[j];combos=list(itertools.combinations(range(len(nb)),3));vols=[];bounds=[];adjusted=[]
    for ii,cc in enumerate(combos):
     v=vec[list(cc)];vol=float(np.linalg.det(v));bound=det_bound(v,delta)
     vols.append(vol);bounds.append(bound);adjusted.append(vol*((-1)**ii))
    # Four centre-relative triple products have alternating orientation.
    if len(nb)==4 and not(all(v>0 for v in adjusted) or all(v<0 for v in adjusted)):
     reason.append('centre_outside_or_on_ligand_tetrahedron')
    if min(abs(v) for v in vols)<=0.1:reason.append('volume_at_or_below_rdkit_0.1A3_tolerance')
    if any(abs(v)<=b for v,b in zip(vols,bounds)):reason.append('sign_not_certified_at_coordinate_delta')
    tag=tags.get(atom.GetChiralTag())
    if tag is None or vols[0]*tag<=0:reason.append('tag_geometry_orientation_disagreement')
    details=dict(min_abs_volume=min(abs(v) for v in vols),max_error_bound=max(bounds),volumes=vols)
  else:
   bond=m.GetBondWithIdx(j);u,v=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx();refs=list(bond.GetStereoAtoms());tag=btags.get(bond.GetStereo())
   if any(any(q.GetIdx()!=j and q.GetBondType()==Chem.BondType.DOUBLE for q in a.GetBonds()) for a in [bond.GetBeginAtom(),bond.GetEndAtom()]):
    reason.append('cumulated_double_bond_requires_separate_stereo_model')
   if len(refs)!=2 or tag is None:reason.append('double_bond_reference_or_tag_unavailable')
   else:
    # Check every explicit substituent choice. A distorted trigonal centre can
    # place nominally opposite substituents on the same side of the bond axis;
    # validating only RDKit's selected reference would miss this ambiguity.
    nu=[a.GetIdx() for a in bond.GetBeginAtom().GetNeighbors() if a.GetIdx()!=v]
    nv=[a.GetIdx() for a in bond.GetEndAtom().GetNeighbors() if a.GetIdx()!=u]
    choices=[]
    for i,k in itertools.product(nu,nv):
     a=x[i]-x[u];b=x[k]-x[v];c=x[v]-x[u]
     alpha=np.cross(a,c);beta=np.cross(b,c);value=float(np.dot(alpha,beta));e=2*delta
     ea=e*(np.linalg.norm(a)+np.linalg.norm(c))+e*e;eb=e*(np.linalg.norm(b)+np.linalg.norm(c))+e*e
     bound=float(ea*np.linalg.norm(beta)+eb*np.linalg.norm(alpha)+ea*eb)
     expected=tag*((-1)**(int(i!=refs[0])+int(k!=refs[1])))
     if value*expected<=0:reason.append('tag_geometry_orientation_disagreement')
     if abs(value)<=bound:reason.append('sign_not_certified_at_coordinate_delta')
     choices.append(dict(references=[i,k],cross_dot=value,error_bound=bound))
    reason=list(dict.fromkeys(reason))
    details=dict(reference_choices=choices)
   # Planarity evidence belongs to this E/Z unit. An unrelated distorted double
   # bond does not erase a reliable local conflict witness at this bond.
   unit=record.get('geometry_evidence',{}).get('ez_units',{}).get(str(j))
   if unit is None or unit.get('passed') is not True:
    reason.append('unit_double_bond_planarity_failed' if unit and unit.get('passed') is False else 'unit_double_bond_planarity_unassessable')
  stats.append(dict(type=typ,index=j,reasons=reason,**details))
  if reason:dropped[key]=reason
 return dropped,stats
def evidence(ms,rec,delta,mappings=None):
 mappings=all_maps(*ms) if mappings is None else mappings
 ds=[descriptors(m) for m in ms];dropped=[{},{}]
 if delta is not None:
  for k,m in enumerate(ms):
   dropped[k]=geometry_constraints(m,rec[k],delta)[0]
   ds[k]={key:(('Unspecified','NoValue') if key in dropped[k] else value) for key,value in ds[k].items()}
 witnesses=[];disagreements=[];compatible=[];tag_compatible=[]
 for index,mp in enumerate(mappings):
  t=tag_compare(ms[0],ms[1],ds[0],ds[1],mp)
  g=local_compare(ms[0],ms[1],ds[0],ds[1],mp)
  comparable=set(t['compared'])&set(g['compared'])
  common=set(t['conflicts'])&set(g['conflicts'])
  disagree=(set(t['conflicts'])^set(g['conflicts']))&comparable
  if disagree:disagreements.append(dict(mapping=index,units=sorted(disagree)))
  if not t['conflicts']:tag_compatible.append(index)
  if not common:compatible.append(index)
  else:
   witness=sorted(common)[0]
   witnesses.append(dict(mapping=index,unit=witness))
 return dict(conflict=not compatible,tag_conflict=not tag_compatible,mappings=len(mappings),
  compatible_mappings=len(compatible),tag_compatible_mappings=len(tag_compatible),witnesses=witnesses,
  comparator_disagreements=disagreements,dropped=[{f'{t}:{i}':reasons for (t,i),reasons in d.items()} for d in dropped])

def classify_pair(molecules,geometry_records):
    """Return three sensitivity states plus complete source label evidence.

    molecules: two RDKit native molecules; geometry_records: two dictionaries
    carrying geometry-source context. Per-unit absolute planarity evidence is
    refreshed directly from the unchanged molecules by this implementation;
    an archived global flatness boolean never substitutes for a local E/Z test.
    A constitutional mismatch or graph-map truncation raises, never certifies D.
    """
    assert len(molecules)==len(geometry_records)==2
    original=[Chem.Mol(m) for m in molecules]
    unsupported_tags=any(a.GetChiralTag() not in [Chem.ChiralType.CHI_UNSPECIFIED,Chem.ChiralType.CHI_TETRAHEDRAL_CW,Chem.ChiralType.CHI_TETRAHEDRAL_CCW] for m in original for a in m.GetAtoms())
    ms=[fresh(m) for m in original]
    assert all(np.array_equal(a.GetConformer().GetPositions(),b.GetConformer().GetPositions()) for a,b in zip(original,ms))
    ids=[Chem.MolToSmiles(m,isomericSmiles=True) for m in ms]
    ds=[descriptors(m) for m in ms]
    geometry_records=[dict(rec,geometry_evidence=evaluate_planarity(m)) for m,rec in zip(ms,geometry_records)]
    complete=[all(v[0]=='Specified' for v in d.values()) for d in ds]
    unsupported=unsupported_tags or any(t not in SUP for d in ds for (t,j) in d) or any(has_unsupported_cumulene(m) for m in ms)
    potential=any(ds)
    maps=all_maps(*ms)
    modes={}
    for mode,delta in [('geometry_0',0.),('geometry_0.001',.001),('geometry_0.01',.01)]:
        ev=evidence(ms,geometry_records,delta,maps)
        if not potential:state='unsupported_unresolved' if unsupported else 'no_detected_potential_stereo'
        else:
            same=all(complete) and ids[0]==ids[1] and not unsupported and not any(ev['dropped']) and not ev['comparator_disagreements']
            state='D' if ev['conflict'] else ('S' if same else 'U')
        modes[mode]=dict(state=state,**ev)
    tetra_centers,double_centers=mapped_potential_counts(ms,ds,maps)
    return dict(identity_sides=ids,stereo_complete_sides=complete,potential_stereo=potential,unsupported=unsupported,
                tetra_centers=tetra_centers,double_centers=double_centers,modes=modes)
