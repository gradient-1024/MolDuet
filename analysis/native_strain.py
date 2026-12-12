"""Fixed-MMFF94s energy calculation on a copy of an original native conformer.

Endpoint admission is applied by native_metrics.strain_endpoints, separately
from energy availability. The input coordinates and molecular object are never
modified. No embedding, isomer selection or Dock calculation occurs.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def coordinate_identity(molecule):
    mol = Chem.RemoveHs(Chem.Mol(molecule))
    Chem.RemoveStereochemistry(mol)
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return (Chem.MolToSmiles(mol, isomericSmiles=True),
            all(str(s.specified) == 'Specified' for s in Chem.FindPotentialStereo(mol)))


def calculate(task):
    identifier, side, raw = task
    model, suffix = identifier.split('__')
    out = dict(id=identifier, side=side, model=model, dataset=suffix.split('_')[0],
               available=False,
               identity_evidence_scope='prepared_native_to_final_labels')
    try:
        mol = Chem.Mol(raw)
        Chem.SanitizeMol(mol)
        Chem.RemoveStereochemistry(mol)
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        original_complete = all(str(s.specified) == 'Specified' for s in Chem.FindPotentialStereo(mol))
        prepared = Chem.AddHs(mol, addCoords=True)
        xyz = prepared.GetConformer().GetPositions().copy()
        heavy = [a.GetIdx() for a in prepared.GetAtoms() if a.GetAtomicNum() > 1]
        properties = AllChem.MMFFGetMoleculeProperties(prepared, mmffVariant='MMFF94s')
        if properties is None:
            out['reason'] = 'MMFF_parameters_unavailable'
            return out
        types = [properties.GetMMFFAtomType(i) for i in range(prepared.GetNumAtoms())]
        fixed = AllChem.MMFFGetMoleculeForceField(prepared, properties)
        for i in heavy:
            fixed.AddFixedPoint(i)
        fixed.Initialize()
        hydrogen_status = int(fixed.Minimize(maxIts=200))
        fixed_energy = float(fixed.CalcEnergy())
        if not np.array_equal(xyz[heavy], prepared.GetConformer().GetPositions()[heavy]):
            raise ValueError('Hydrogen relaxation changed heavy-atom coordinates')
        relaxed = Chem.Mol(prepared)
        free = AllChem.MMFFGetMoleculeForceField(relaxed, properties)
        free.Initialize()
        energy = float(free.CalcEnergy())
        local_status = int(free.Minimize(maxIts=500))
        final = float(free.CalcEnergy())
        if types != [properties.GetMMFFAtomType(i) for i in range(prepared.GetNumAtoms())]:
            raise ValueError('MMFF parameterization changed')
        if not np.isfinite([energy, final, fixed_energy]).all():
            raise ValueError('Nonfinite energy')
        source_identity, source_complete = coordinate_identity(prepared)
        final_identity, final_complete = coordinate_identity(relaxed)
        drop = energy - final
        out.update(available=True, native_energy=energy, relaxed_energy=final,
                   fixed_energy=fixed_energy, rebuild_energy_delta=energy-fixed_energy,
                   strain=drop, strain_per_heavy_atom=drop/len(heavy), heavy_atoms=len(heavy),
                   hydrogen_converged=hydrogen_status == 0, local_converged=local_status == 0,
                   nonnegative=drop >= -1e-6, source_identity_complete=original_complete and source_complete,
                   label_source_identity=source_identity, prepared_native_identity=source_identity,
                   final_identity=final_identity,
                   stereo_preserved=original_complete and source_complete and final_complete and source_identity == final_identity)
    except Exception as error:
        out['reason'] = type(error).__name__ + ': ' + str(error)
    return out
