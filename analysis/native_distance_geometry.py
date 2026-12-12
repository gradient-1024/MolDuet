"""Uniform native-coordinate G01--G03; no sampling or coordinate alteration.

The archived molecule is immutable. Stereo is refreshed only in an evaluation
copy, before the frozen RDKit distance bounds are built. Hydrogen atoms are not
added/removed; pairs involving explicit H are excluded from geometric checks.
"""
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem.rdDistGeom import GetMoleculeBoundsMatrix

PROTOCOL = 'native_DG_fresh_from_original_3D_v1'
KEYS = ('bond_lengths', 'bond_angles', 'internal_steric_clash')
BOUNDS_PARAMETERS = dict(set15bounds=True, scaleVDW=True,
                         doTriangleSmoothing=True, useMacrocycle14config=False)

def evaluate_distance_geometry(original):
    if rdBase.rdkitVersion != '2024.03.4':
        raise RuntimeError('Frozen protocol requires RDKit 2024.03.4')
    evidence = dict(protocol=PROTOCOL, rdkit=rdBase.rdkitVersion,
                    bounds_parameters=BOUNDS_PARAMETERS.copy(), checks={},
                    coordinate_changes=False, stereo_completeness_gate=False)
    flags = dict.fromkeys(KEYS)
    if original.GetNumConformers() == 0:
        return dict(flags=flags, evidence=dict(evidence, unavailable_reason='no_conformer'))
    xyz = np.asarray(original.GetConformer().GetPositions(), dtype=np.float64)
    if not np.isfinite(xyz).all():
        return dict(flags=flags, evidence=dict(evidence, unavailable_reason='nonfinite_coordinates'))
    m = Chem.Mol(original)
    try:
        Chem.SanitizeMol(m)
        Chem.RemoveStereochemistry(m)
        Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
        # Match the frozen PoseBusters check_geometry(sanitize=True) entry.
        # This second sanitization matters after 3D assignment (e.g. SP3 tags
        # on atoms with archived aromatic/hybridization attributes).
        Chem.SanitizeMol(m)
        assert np.array_equal(xyz, m.GetConformer().GetPositions())
        assert m.GetNumAtoms() == original.GetNumAtoms()
        bounds = GetMoleculeBoundsMatrix(m, **BOUNDS_PARAMETERS)
    except Exception as exc:
        return dict(flags=flags, evidence=dict(evidence, unavailable_reason=type(exc).__name__+': '+str(exc)))
    adj = [set(n.GetIdx() for n in a.GetNeighbors()) for a in m.GetAtoms()]
    pools = {k: [] for k in KEYS}
    for i in range(m.GetNumAtoms()):
        if m.GetAtomWithIdx(i).GetAtomicNum() == 1: continue
        for j in range(i+1, m.GetNumAtoms()):
            if m.GetAtomWithIdx(j).GetAtomicNum() == 1: continue
            key = KEYS[0] if j in adj[i] else KEYS[1] if adj[i]&adj[j] else KEYS[2]
            d = float(np.linalg.norm(xyz[i]-xyz[j])); lo=float(bounds[j,i]); hi=float(bounds[i,j])
            lower = (.70 if key == KEYS[2] else .75)*lo
            upper = None if key == KEYS[2] else 1.25*hi
            margin = min(d-lower, upper-d) if upper is not None else d-lower
            pools[key].append(dict(atom_indices=[i,j], distance_A=d, bounds_lower_A=lo,
                bounds_upper_A=hi, allowed_lower_A=lower, allowed_upper_A=upper,
                signed_margin_A=margin, passed=bool(margin >= 0)))
    for key, pairs in pools.items():
        failed = [p for p in pairs if not p['passed']]
        flags[key] = not failed
        evidence['checks'][key] = dict(assessable=True, pairs=len(pairs),
            failed_pairs=failed, most_extreme_pair=min(pairs,key=lambda p:p['signed_margin_A']) if pairs else None,
            passed=flags[key])
    assert np.array_equal(xyz, original.GetConformer().GetPositions())
    return dict(flags=flags, evidence=evidence)
