"""Read portable saved tensors and reconstruct molecules without model inference."""
from functools import lru_cache
from importlib import metadata, util
from io import BytesIO
import json
import re
from pathlib import Path, PureWindowsPath
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FLOWR_MODELS = {'Full', 'N1', 'N2', 'N3', 'LateFusion', 'SimpleFusion'}
ATOMS = ['<PAD>', 'H', 'B', 'C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'Se', 'Br', 'I', 'Bi']
CHARGES = ['<PAD>', 0, 1, 2, 3, -1, -2, -3]
DUALDIFF_V3_POLICY = 'official_baseline_paths_20261027_v3'
DUALDIFF_ATOMS = [(1, False), (6, False), (6, True), (7, False), (7, True),
                  (8, False), (8, True), (9, False), (15, False), (15, True),
                  (16, False), (16, True), (17, False)]
FUSEDIFF_ATOMS = [(1, False), (5, False), (6, False), (6, True), (7, False),
                 (7, True), (8, False), (8, True), (9, False), (15, False),
                 (15, True), (16, False), (16, True), (17, False), (35, False), (53, False)]


def repository_path(root, relative):
    """All index paths are relative to the checkout, not to the index file."""
    root = Path(root).resolve()
    if (not isinstance(relative, str) or '\\' in relative
            or Path(relative).is_absolute() or PureWindowsPath(relative).drive):
        raise ValueError('Expected a forward-slash repository-relative path')
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Path leaves the checkout')
    return result


def read_record(tensors, description):
    """Restore the complete saved tree as NumPy arrays and Python containers.

    Inputs may be file paths or bytes, allowing archive reads without extraction.
    No pickle or PyTorch installation is used. Array dtype and shape declarations
    are mandatory; unused/missing arrays and nonfinite tensor values are errors.
    """
    if isinstance(description, bytes):
        description = json.loads(description)
    elif not isinstance(description, dict):
        description = json.loads(Path(description).read_text(encoding='utf-8'))
    if description.get('schema_version') != 1:
        raise ValueError('Unsupported raw-output schema version')
    source = BytesIO(tensors) if isinstance(tensors, bytes) else tensors
    used = set()
    with np.load(source, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError('Duplicate array keys')

        def restore(value):
            if isinstance(value, dict) and '$array' in value:
                key = value['$array']
                if key in used:
                    raise ValueError('Repeated array reference')
                used.add(key)
                array = archive[key]
                if array.dtype.hasobject or array.dtype.str != value['dtype'] or list(array.shape) != value['shape']:
                    raise ValueError('Array dtype/shape differs from its declaration')
                if not np.isfinite(array).all():
                    raise ValueError('Nonfinite saved tensor')
                return array.copy()
            if isinstance(value, dict) and '$tuple' in value:
                return tuple(restore(item) for item in value['$tuple'])
            if isinstance(value, dict) and '$numpy_scalar' in value:
                return np.asarray(value['$numpy_scalar'], dtype=value['dtype'])[()]
            if isinstance(value, dict):
                return {key: restore(item) for key, item in value.items()}
            if isinstance(value, list):
                return [restore(item) for item in value]
            return value

        raw = restore(description['raw'])
        if used != set(archive.files):
            raise ValueError('Unreferenced arrays in tensor file')
    return raw


@lru_cache(maxsize=None)
def _reconstruction(name):
    path = ROOT / 'third_party' / 'raw_decoders' / (name + '_reconstruct.py')
    spec = util.spec_from_file_location('molduet_raw_' + name, path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_environment(model):
    """Use the tested reconstruction environment, especially for OpenBabel."""
    from rdkit import rdBase
    expected = '2025.03.6' if model == 'DualDiff' else '2024.03.4'
    if rdBase.rdkitVersion != expected:
        raise RuntimeError(f'{model} decoding requires RDKit {expected}; see docs/RAW_OUTPUTS.md')
    if model == 'DualDiff':
        if not sys.platform.startswith('linux'):
            raise RuntimeError('DualDiff reconstruction requires Linux; use the documented environment')
        if metadata.version('openbabel-wheel') != '3.1.1.22':
            raise RuntimeError('DualDiff requires openbabel-wheel==3.1.1.22')


def _flowr(raw):
    # MolBuilder's argmax vocabularies and strict lower-triangle bond ordering.
    # No valence repair, hydrogen addition, embedding or optimization.
    from rdkit import Chem
    n = int(raw['mask'][0].sum())
    graph = raw['graph']
    expected = {'atomics': (1, n, 15), 'charges': (1, n, 8), 'bonds': (1, n, n, 5)}
    for key, shape in expected.items():
        value = graph[key]
        if value.shape != shape or not np.all((value == 0) | (value == 1)) or not np.all(value.sum(-1) == 1):
            raise ValueError('Invalid terminal categorical tensor: ' + key)
    atoms = graph['atomics'][0].argmax(-1)
    charges = graph['charges'][0].argmax(-1)
    adjacency = graph['bonds'][0].argmax(-1)
    if np.any(atoms == 0) or np.any(charges == 0):
        raise ValueError('Padding token at a real atom')
    bond_types = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
                  3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}
    molecules = []
    for coordinates in raw['coordinates']:
        if coordinates.shape != (1, n, 3):
            raise ValueError('Invalid coordinate shape')
        edit = Chem.EditableMol(Chem.Mol())
        for atomic, charge in zip(atoms, charges):
            atom = Chem.Atom(ATOMS[int(atomic)])
            atom.SetFormalCharge(CHARGES[int(charge)])
            edit.AddAtom(atom)
        conformer = Chem.Conformer(n)
        for i, xyz in enumerate(coordinates[0].tolist()):
            conformer.SetAtomPosition(i, xyz)
        mol = edit.GetMol()
        mol.AddConformer(conformer)
        edit = Chem.EditableMol(mol)
        for i, j in zip(*np.nonzero(np.tril(adjacency, -1))):
            edit.AddBond(int(i), int(j), bond_types[int(adjacency[i, j])])
        mol = edit.GetMol()
        for atom in mol.GetAtoms():
            atom.UpdatePropertyCache(strict=False)
        molecules.append(mol)
    return molecules


def _fusediff(raw):
    # Equivalent to FeatureComplex('aromatic').decode_output for the released
    # 16-node-class, 5-edge-class outputs. The original official repair routine
    # is retained in third_party/raw_decoders/fusediff_reconstruct.py.
    from scipy.special import softmax
    pred_node = softmax(raw['node_logits'], axis=-1)
    atom_type = pred_node.argmax(-1)
    atom_prob = pred_node.max(-1)
    keep_atom = atom_type < 16
    renumber = -np.ones(len(atom_type), dtype=np.int64)
    renumber[keep_atom] = np.arange(keep_atom.sum())
    elements = np.array([FUSEDIFF_ATOMS[i][0] for i in atom_type[keep_atom]])
    pred_edge = softmax(raw['edge_logits'], axis=-1)
    edge_type = pred_edge.argmax(-1)
    keep_edge = (edge_type > 0) & (edge_type <= 4)
    index = renumber[raw['ij'][:, keep_edge]]
    present = (index >= 0).all(axis=0)
    index = index[:, present]
    bond_type = edge_type[keep_edge][present]
    bond_prob = pred_edge.max(-1)[keep_edge][present]
    common = dict(element=elements, atom_prob=atom_prob[keep_atom],
                  bond_index=np.concatenate([index, index[::-1]], axis=1),
                  bond_type=np.concatenate([bond_type, bond_type]),
                  bond_prob=np.concatenate([bond_prob, bond_prob]))
    decoder = _reconstruction('fusediff')
    return [decoder.reconstruct_from_generated_with_edges(
        dict(common, atom_pos=raw[f'coords_{side}'][keep_atom]), add_edge=None) for side in (0, 1)]


def decode_attempt(raw, model, *, batch_index=None, transform_A_to_B=None):
    """Return native molecule objects. Reconstruction failures raise normally.

    Chemical validity is separate: use assess_molecule for each returned object.
    DualDiff's one conformation is mapped back to the two receptor frames.
    """
    require_environment(model)
    if model in FLOWR_MODELS:
        return _flowr(raw)
    if model == 'FuseDiff':
        return _fusediff(raw)
    if model != 'DualDiff':
        raise ValueError('Unknown model: ' + model)
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms
    if batch_index is None or transform_A_to_B is None:
        raise ValueError('DualDiff needs its batch row and A-to-B transform')
    pos = np.asarray(raw['pos'][batch_index], dtype=np.float64)
    types = raw['v'][batch_index]
    numbers = [DUALDIFF_ATOMS[int(i)][0] for i in types]
    aromatic = [DUALDIFF_ATOMS[int(i)][1] for i in types]
    mol = _reconstruction('dualdiff').reconstruct_from_generated(pos, numbers, aromatic)
    Chem.SanitizeMol(mol)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError('disconnected reconstruction')
    transform = np.asarray(transform_A_to_B, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('Invalid alignment transform')
    a = Chem.Mol(mol)
    rdMolTransforms.TransformConformer(a.GetConformer(), np.linalg.inv(transform))
    return [a, mol]


def require_dualdiff_v3_environment():
    """The current evaluation decoder is distinct from the archived replay."""
    from rdkit import rdBase
    from openbabel import openbabel as ob
    if rdBase.rdkitVersion != '2024.03.4':
        raise RuntimeError('DualDiff V3 requires RDKit 2024.03.4; see docs/RAW_OUTPUTS.md')
    if not sys.platform.startswith('linux') or ob.OBReleaseVersion() != '3.1.0':
        raise RuntimeError('DualDiff V3 requires Linux and OpenBabel library 3.1.0')


def _sanitize_dualdiff_v3(mol):
    """Apply the official evaluator's single N(4) -> N+ exception only."""
    from rdkit import Chem
    repaired = False
    try:
        Chem.SanitizeMol(mol)
    except Chem.rdchem.AtomValenceException as error:
        index = re.findall(r'Explicit valence for atom # ([0-9]+) N, 4, is greater than permitted', str(error))
        if not index:
            raise
        mol.GetAtomWithIdx(int(index[0])).SetFormalCharge(1)
        Chem.SanitizeMol(mol)
        repaired = True
    return repaired


def decode_dualdiff_v3(raw, *, batch_index, transform_A_to_B):
    """Return (two molecules, policy metadata) using the explicit V3 decoder.

    Unlike historical ``decode_attempt(..., 'DualDiff')``, this uses RDKit
    2024.03.4 and the official evaluator's narrow N(4) charge correction. No
    tensors, coordinates, atom types, bonds, or stereo labels are resampled.
    The returned molecules retain double-precision coordinates; serialization
    precision is a separate, explicitly chosen output option.
    """
    require_dualdiff_v3_environment()
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms
    pos = np.array(raw['pos'][batch_index], dtype=np.float64, copy=True)
    types = np.array(raw['v'][batch_index], copy=True)
    if pos.shape != (len(types), 3) or not np.isfinite(pos).all():
        raise ValueError('Invalid DualDiff coordinates')
    if not np.issubdtype(types.dtype, np.integer) or np.any(types<0) or np.any(types>=len(DUALDIFF_ATOMS)):
        raise ValueError('Invalid DualDiff atom classes')
    transform = np.asarray(transform_A_to_B, dtype=np.float64)
    if transform.shape != (4,4) or not np.isfinite(transform).all():
        raise ValueError('Invalid alignment transform')
    inverse = np.linalg.inv(transform)
    numbers = [DUALDIFF_ATOMS[int(i)][0] for i in types]
    aromatic = [DUALDIFF_ATOMS[int(i)][1] for i in types]
    mol = _reconstruction('dualdiff').reconstruct_from_generated(pos, numbers, aromatic)
    repaired = _sanitize_dualdiff_v3(mol)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError('disconnected reconstruction')
    a = Chem.Mol(mol)
    rdMolTransforms.TransformConformer(a.GetConformer(), inverse)
    return [a,mol], dict(decoder_policy=DUALDIFF_V3_POLICY,
                        official_N4_charge_repair=repaired, native_coordinates_preserved=True)


def _stereo_diagnostics(mol):
    """Optional observations; they never determine chemical eligibility."""
    from rdkit import Chem
    observed = Chem.Mol(mol)
    potential = list(Chem.FindPotentialStereo(observed))
    result = dict(status='ok',
                  recorded_supported_units_complete=all(str(s.specified)=='Specified' for s in potential),
                  recorded_potential_stereo=len(potential))
    if not observed.GetNumConformers():
        result['from3d_status']='unavailable_no_conformer'
        return result
    Chem.RemoveStereochemistry(observed)
    Chem.AssignStereochemistryFrom3D(observed, replaceExistingTags=True)
    Chem.AssignStereochemistry(observed, cleanIt=True, force=True)
    result.update(from3d_status='ok', identity_3d=Chem.MolToSmiles(observed,isomericSmiles=True),
                  from3d_supported_units_complete=all(str(s.specified)=='Specified' for s in Chem.FindPotentialStereo(observed)))
    return result


def assess_molecule(molecule):
    """Chemical validity is sanitization + a nonempty connected graph.

    Missing/partial stereo and expected stereo diagnostic errors do not make a
    molecule chemically invalid. Unexpected runtime/environment failures still
    propagate. ``identity`` preserves recorded labels; 3D perception is separate.
    The caller's molecular object is never changed.
    """
    from rdkit import Chem
    mol=Chem.Mol(molecule)
    try:
        Chem.SanitizeMol(mol)
    except Chem.rdchem.MolSanitizeException as exc:
        return dict(valid=False, error=type(exc).__name__, error_message=str(exc), stage='chemical_sanitization')
    if mol.GetNumAtoms()==0:
        return dict(valid=False,error='empty',stage='chemical_graph')
    if len(Chem.GetMolFrags(mol))!=1:
        return dict(valid=False,error='disconnected',stage='chemical_graph')
    result=dict(valid=True,identity=Chem.MolToSmiles(mol,isomericSmiles=True))
    try:
        result['stereo_diagnostics']=_stereo_diagnostics(mol)
    except ValueError as exc:
        result['stereo_diagnostics']=dict(status='error',error=type(exc).__name__,error_message=str(exc))
    return result
