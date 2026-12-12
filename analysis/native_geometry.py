"""Rigid-motion invariant native planarity, without coordinate modification.

Matched aromatic and six-heavy-atom C=C groups, and every noncumulated RDKit
potential Bond_Double, use a 0.25 Angstrom cutoff. Each potential double-bond
unit includes both endpoints and all explicit heavy neighbours. No H is
constructed and no stereo-label completeness filter is used. Missing or degenerate evidence is None, never a geometry failure
or a positive pass. Cumulated double bonds require a separate stereo model.
"""
import numpy as np
from rdkit import Chem

FLATNESS_THRESHOLD = 0.25
AROMATIC_SMARTS = (
    '[ar5^2]1[ar5^2][ar5^2][ar5^2][ar5^2]1',
    '[ar6^2]1[ar6^2][ar6^2][ar6^2][ar6^2][ar6^2]1',
)
DOUBLE_GROUP_SMARTS = '[C;X3;^2](*)(*)=[C;X3;^2](*)(*)'

def three_valued_all(values):
    values=list(values)
    if any(v is False for v in values): return False
    if any(v is None for v in values): return None
    if not all(v is True for v in values): raise TypeError('Expected bool or None')
    return True

def plane_evidence(xyz, atom_indices, minimum_points=4):
    """Euclidean distance to the least-squares plane; SVD normal sign cancels."""
    ids=sorted(set(int(i) for i in atom_indices));x=np.asarray(xyz,dtype=np.float64)[ids]
    result=dict(atom_indices=ids,assessable=False,passed=None,max_absolute_distance=None,
                threshold=FLATNESS_THRESHOLD,reasons=[])
    if len(ids)<minimum_points:
        result['reasons']=['insufficient_explicit_heavy_points'];return result
    if not np.isfinite(x).all():
        result['reasons']=['nonfinite_coordinates'];return result
    centred=x-x.mean(axis=0)
    # Numerical-rank tolerance derives only from dtype, scale and matrix size.
    tolerance=float(64*np.finfo(np.float64).eps*max(x.shape)*max(1.,np.linalg.norm(centred)))
    _,singular,vh=np.linalg.svd(centred,full_matrices=False)
    result.update(singular_values=singular.tolist(),numeric_rank_tolerance=tolerance)
    if len(singular)<2 or singular[1]<=tolerance:
        result['reasons']=['collinear_or_coincident_heavy_points'];return result
    if len(singular)>2 and singular[-2]-singular[-1]<=tolerance:
        result['reasons']=['nonunique_best_fit_plane'];return result
    distance=float(np.max(np.abs(centred@vh[-1])))
    result.update(assessable=True,passed=bool(distance<=FLATNESS_THRESHOLD),max_absolute_distance=distance)
    if not result['passed']:result['reasons']=['maximum_absolute_plane_distance_exceeds_0.25A']
    return result

def evaluate_planarity(molecule):
    """Return matched-group evidence, per-potential-E/Z evidence and tri-state flags.

    Uses an independent molecule copy; all returned indices refer to the caller's
    unchanged atom order. Potential stereo is refreshed from existing coordinates.
    """
    m=Chem.Mol(molecule);Chem.SanitizeMol(m)
    Chem.RemoveStereochemistry(m);Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
    Chem.AssignStereochemistry(m,cleanIt=True,force=True)
    xyz=m.GetConformer().GetPositions()
    arom=[];matched=[]
    for smarts in AROMATIC_SMARTS:
        for match in m.GetSubstructMatches(Chem.MolFromSmarts(smarts)):
            arom.append(dict(smarts=smarts,**plane_evidence(xyz,match)))
    for match in m.GetSubstructMatches(Chem.MolFromSmarts(DOUBLE_GROUP_SMARTS)):
        matched.append(dict(smarts=DOUBLE_GROUP_SMARTS,**plane_evidence(xyz,match)))
    units={}
    for descriptor in Chem.FindPotentialStereo(m):
        if str(descriptor.type)!='Bond_Double':continue
        idx=int(descriptor.centeredOn);bond=m.GetBondWithIdx(idx);u,v=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        neighbours=[[a.GetIdx() for a in m.GetAtomWithIdx(end).GetNeighbors()
                     if a.GetIdx()!=other and a.GetAtomicNum()>1] for end,other in [(u,v),(v,u)]]
        atoms={u,v,*neighbours[0],*neighbours[1]}
        e=plane_evidence(xyz,atoms)
        e.update(bond_index=idx,endpoints=[u,v],endpoint_elements=[m.GetAtomWithIdx(k).GetSymbol() for k in (u,v)],
                 explicit_heavy_substituents=neighbours,recorded_status=str(descriptor.specified),
                 scope='noncumulated_potential_Bond_Double')
        cumulative=any(b.GetIdx()!=idx and b.GetBondType()==Chem.BondType.DOUBLE
                       for k in (u,v) for b in m.GetAtomWithIdx(k).GetBonds())
        reasons=[]
        if cumulative:reasons.append('cumulated_double_bond_requires_separate_model')
        if not all(neighbours):reasons.append('missing_explicit_heavy_substituent_at_endpoint')
        scale=max(1.,float(np.linalg.norm(xyz[list(atoms)]-xyz[list(atoms)].mean(axis=0))))
        axis_tolerance=64*np.finfo(np.float64).eps*max(3,len(atoms))*scale
        if np.linalg.norm(xyz[v]-xyz[u])<=axis_tolerance:reasons.append('numerically_degenerate_double_bond_axis')
        if reasons:e.update(assessable=False,passed=None,reasons=reasons+e['reasons'])
        units[str(idx)]=e
    matched_pass=three_valued_all(x['passed'] for x in matched)
    combined_pass=three_valued_all([x['passed'] for x in matched]+[x['passed'] for x in units.values()])
    return dict(protocol='absolute_plane_distance_and_explicit_potential_EZ_v1',threshold=FLATNESS_THRESHOLD,
                aromatic_groups=arom,matched_double_groups=matched,ez_units=units,
                aromatic_ring_flatness=three_valued_all(x['passed'] for x in arom),
                matched_double_bond_flatness=matched_pass,
                double_bond_flatness=combined_pass)
