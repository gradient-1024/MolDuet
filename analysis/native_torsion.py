"""Permutation-invariant mapped native dihedral-change protocol.

This is an explicit metric revision, not a silent tie-break adjustment. Each
frozen rotatable bond uses ALL directly attached heavy endpoint combinations.
The maximum circular angle difference for that bond is a conservative local
deformation statistic, not a claim to measure a pure rigid bond-axis rotation.
Only complete stereochemistry-preserving graph maps are admissible. Mapping
choice is global: first minimize proper-rotation heavy-atom RMSD, then minimize
the descending vector of per-bond maxima among numerical RMSD co-optima.
"""
import math
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Lipinski

PROTOCOL = 'global_map_all_heavy_endpoints_dihedral_v1'
RMSD_TIE_TOLERANCE_A = 1e-7
MAP_LIMIT = 100001
NUMERICAL_DIRECTION_TOLERANCE = 64 * np.finfo(np.float64).eps

def _fresh(original):
    m=Chem.Mol(original);Chem.SanitizeMol(m);Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
    Chem.AssignStereochemistry(m,cleanIt=True,force=True)
    return m

def _signature(a):
    return (a.GetAtomicNum(),a.GetFormalCharge(),a.GetIsotope(),a.GetIsAromatic(),a.GetTotalNumHs(),a.GetNumRadicalElectrons())

def complete_stereo_maps(a,b):
    """Whole, equal-sized connected graphs only; never partial matches."""
    if a.GetNumAtoms()!=b.GetNumAtoms() or a.GetNumBonds()!=b.GetNumBonds():
        raise ValueError('Different graph sizes')
    if len(Chem.GetMolFrags(a))!=1 or len(Chem.GetMolFrags(b))!=1:
        raise ValueError('Expected single connected molecular graphs')
    if Chem.MolToSmiles(a,isomericSmiles=True)!=Chem.MolToSmiles(b,isomericSmiles=True):
        raise ValueError('Different supported stereochemical identities')
    matches=b.GetSubstructMatches(a,uniquify=False,useChirality=True,maxMatches=MAP_LIMIT)
    if len(matches)>=MAP_LIMIT:raise ValueError('Full graph map enumeration limit reached')
    maps=[]
    for mp in matches:
        if len(mp)!=a.GetNumAtoms() or len(set(mp))!=b.GetNumAtoms():continue
        if not all(_signature(a.GetAtomWithIdx(i))==_signature(b.GetAtomWithIdx(j)) for i,j in enumerate(mp)):continue
        edges_ok=True
        for edge in a.GetBonds():
            target=b.GetBondBetweenAtoms(mp[edge.GetBeginAtomIdx()],mp[edge.GetEndAtomIdx()])
            if target is None or target.GetBondType()!=edge.GetBondType() or target.GetIsAromatic()!=edge.GetIsAromatic():
                edges_ok=False;break
        if not edges_ok:continue
        maps.append(tuple(mp))
    if not maps:raise ValueError('No full stereochemistry-preserving graph mapping')
    return maps

def proper_rmsd(x,y):
    a=x-x.mean(axis=0);b=y-y.mean(axis=0)
    u,_,vt=np.linalg.svd(a.T@b)
    u[:,-1]*=np.linalg.det(u@vt)
    return float(np.sqrt(np.mean(np.sum((a@(u@vt)-b)**2,axis=1))))

def dihedral_degrees(x,atoms):
    """Signed atan2 angle or None for numerically undefined directions."""
    a,b,c,d=x[list(atoms)]
    axis=c-b;la=float(np.linalg.norm(axis))
    left=a-b;right=d-c;ll=float(np.linalg.norm(left));lr=float(np.linalg.norm(right))
    if not all(math.isfinite(v) and v>0 for v in (la,ll,lr)):return None
    axis=axis/la
    left=left-axis*np.dot(left,axis);right=right-axis*np.dot(right,axis)
    if np.linalg.norm(left)<=NUMERICAL_DIRECTION_TOLERANCE*ll or np.linalg.norm(right)<=NUMERICAL_DIRECTION_TOLERANCE*lr:return None
    return float(np.degrees(np.arctan2(np.dot(np.cross(axis,left),right),np.dot(left,right))))

def eligible_bonds(m):
    # Sorted indices determine display ordering only. Every matched undirected
    # bond and every endpoint combination are retained; no representative atom.
    result=[]
    for j,k in sorted({tuple(sorted(pair)) for pair in m.GetSubstructMatches(Lipinski.RotatableBondSmarts)}):
        left=sorted(n.GetIdx() for n in m.GetAtomWithIdx(j).GetNeighbors() if n.GetIdx()!=k and n.GetAtomicNum()>1)
        right=sorted(n.GetIdx() for n in m.GetAtomWithIdx(k).GetNeighbors() if n.GetIdx()!=j and n.GetAtomicNum()>1)
        if left and right:result.append(((j,k),[(i,j,k,l) for i in left for l in right]))
    return result

def evaluate_torsion_change(original_a,original_b):
    """Evaluate one native pair without changing its molecules or coordinates.

The output's diagnostics use input indices, but scalar values and the multiset
of bond maxima are invariant to independent atom permutations and A/B swap.
If any eligible angle is unavailable, the candidate aggregate is None. A
numerically undefined angle is not silently removed from a maximum.
"""
    if rdBase.rdkitVersion!='2024.03.4':raise RuntimeError('Frozen protocol requires RDKit 2024.03.4')
    original_bytes=(original_a.ToBinary(),original_b.ToBinary())
    if original_a.GetNumConformers()==0 or original_b.GetNumConformers()==0:
        raise ValueError('Original conformers required')
    a,b=_fresh(original_a),_fresh(original_b)
    x=a.GetConformer().GetPositions();y=b.GetConformer().GetPositions()
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite coordinates')
    if a.GetNumAtoms()!=a.GetNumHeavyAtoms() or b.GetNumAtoms()!=b.GetNumHeavyAtoms():
        raise ValueError('Frozen native torsion input is explicit-heavy-atom only')
    maps=complete_stereo_maps(a,b);bonds=eligible_bonds(a)
    distances=np.asarray([proper_rmsd(x,y[list(mp)]) for mp in maps])
    minimum=float(distances.min());admitted=[i for i,v in enumerate(distances) if v<=minimum+RMSD_TIE_TOLERANCE_A]
    alternatives=[]
    for mi in admitted:
        mapped=y[list(maps[mi])];details=[];unknown=False
        for central,quads in bonds:
            angles=[]
            for q in quads:
                pa,pb=dihedral_degrees(x,q),dihedral_degrees(mapped,q)
                delta=None if pa is None or pb is None else abs((pa-pb+180)%360-180)
                if delta is None:unknown=True
                angles.append(dict(atoms=list(q),native_A_angle=pa,native_B_angle=pb,absolute_change=delta))
            v=None if any(q['absolute_change'] is None for q in angles) else max(q['absolute_change'] for q in angles)
            details.append(dict(bond=list(central),endpoint_combinations=angles,absolute_change=v))
        vector=None if unknown else sorted((d['absolute_change'] for d in details),reverse=True)
        alternatives.append(dict(map_index=mi,bond_changes=details,sorted_bond_maxima=vector))
    # If one RMSD-equivalent map cannot be evaluated, report unavailable rather
    # than letting missingness select a favourable admissible map.
    unavailable=any(r['sorted_bond_maxima'] is None for r in alternatives)
    if unavailable:
        chosen=None;vector=None;ties=[]
    else:
        vector=min(r['sorted_bond_maxima'] for r in alternatives)
        ties=[r for r in alternatives if r['sorted_bond_maxima']==vector]
        chosen=ties[0]  # diagnostic atom labels only; all scalar values identical
    maximum=max(vector) if vector else None;mean=float(np.mean(vector)) if vector else None
    result=dict(protocol=PROTOCOL,rdkit=rdBase.rdkitVersion,mapping_count=len(maps),
        minimum_proper_RMSD_A=minimum,RMSD_tie_tolerance_A=RMSD_TIE_TOLERANCE_A,
        RMSD_cooptimal_maps=len(admitted),scalar_cooptimal_maps=len(ties),
        map_selection='proper-RMSD minimum within fixed absolute tolerance, then lexicographic minimum descending per-bond maximum vector; one global map',
        eligible_bonds=len(bonds),torsion_count=len(bonds),torsion_max=maximum,torsion_mean=mean,
        unavailable=unavailable,unavailable_reason='undefined_endpoint_angle_in_RMSD_cooptimal_mapping' if unavailable else None,
        sorted_bond_maxima=vector,chosen_mapping=list(maps[chosen['map_index']]) if chosen else None,
        torsion_changes=chosen['bond_changes'] if chosen else [],
        no_torsion=len(bonds)==0,coordinate_changes=False)
    assert original_bytes==(original_a.ToBinary(),original_b.ToBinary())
    assert np.array_equal(x,original_a.GetConformer().GetPositions()) and np.array_equal(y,original_b.GetConformer().GetPositions())
    return result
