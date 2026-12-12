"""G06--G08 on native coordinates and the prepared receptor's original frame."""
import numpy as np
from scipy.spatial import cKDTree
from rdkit import Chem, rdBase, DataStructs
from rdkit.Chem.rdShapeHelpers import ShapeTverskyIndex

PROTOCOL = 'native_receptor_geometry_v1'
KEYS = ('protein-ligand_maximum_distance', 'minimum_distance_to_protein',
        'volume_overlap_with_protein')
EXCLUDED_ELEMENTS = ('H', 'Li', 'Be', 'Na', 'Mg', 'Cl', 'K', 'Ca', 'Mn', 'Fe',
                     'Co', 'Ni', 'Cu', 'Zn', 'Br', 'Rb', 'Mo', 'Cd')
EXCLUDED_RESIDUES = ('HOH', 'FES', 'MOS', 'PO3', 'PO4', 'PPK', 'SO3', 'SO4', 'VO4')
PARAMETERS = {
    'receptor_parse': dict(sanitize=False, removeHs=False, proximityBonding=False),
    'receptor_selection': {
        'pdb_residue_metadata_required': True,
        'excluded_elements': list(EXCLUDED_ELEMENTS),
        'excluded_residue_names': list(EXCLUDED_RESIDUES),
        'organic_HETATM_with_residue_metadata': 'retained',
    },
    'G06': dict(maximum_nearest_distance_A=5.0, ligand_atoms='heavy'),
    'G07': dict(search_distance_A=6.0, radius_type='RDKit_vdw', radius_scale=1.0,
                minimum_radius_ratio=0.75, ligand_atoms='heavy'),
    'G08': dict(search_distance_A=4.8, neighbour_search_ligand_atoms='all_explicit',
                maximum_overlap=0.075, alpha=1.0, beta=0.0, vdwScale=0.8,
                gridSpacing=0.5, bitsPerPoint='TWOBITVALUE', stepSize=0.25,
                maxLayers=-1, ignoreHs=True),
    'empty_selected_receptor_or_neighbourhood': {
        'G06': 'fails when there is no receptor atom within 5 A',
        'G07': 'passes with no clash pairs', 'G08': 'passes with zero overlap',
    },
    'coordinates': 'input conformer coordinates; no alignment, embedding or minimization',
}


def require_runtime():
    if rdBase.rdkitVersion != '2024.03.4':
        raise RuntimeError('Native geometry requires RDKit 2024.03.4')


def atom_subset(mol, indices):
    """Retain atoms in original order, including their coordinates and metadata."""
    keep=set(indices); out=Chem.RWMol(mol)
    out.BeginBatchEdit()
    for i in range(mol.GetNumAtoms()-1, -1, -1):
        if i not in keep:out.RemoveAtom(i)
    out.CommitBatchEdit()
    return out.GetMol()


def receptor_indices(mol):
    return [a.GetIdx() for a in mol.GetAtoms()
            if a.GetSymbol() not in EXCLUDED_ELEMENTS
            and a.GetPDBResidueInfo() is not None
            and a.GetPDBResidueInfo().GetResidueName() not in EXCLUDED_RESIDUES]


def prepare_receptor(mol):
    require_runtime()
    if mol is None or mol.GetNumConformers()==0:
        raise ValueError('Receptor PDB must parse with a conformer')
    ids=receptor_indices(mol); selected=atom_subset(mol, ids)
    xyz=np.asarray(selected.GetConformer().GetPositions(), dtype=np.float64)
    if not np.isfinite(xyz).all():raise ValueError('Nonfinite selected receptor coordinates')
    radii=np.array([Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum()) for a in selected.GetAtoms()])
    return dict(mol=selected, xyz=xyz, radii=radii, original_indices=ids,
                tree=cKDTree(xyz) if ids else None,
                selection=dict(input_atoms=mol.GetNumAtoms(), selected_atoms=len(ids),
                    retained_organic_HETATM_atoms=sum(a.GetPDBResidueInfo().GetIsHeteroAtom() for a in selected.GetAtoms())))


def evaluate_receptor_geometry(mol, receptor):
    """Compute explicit distances, clash witnesses and the RDKit overlap value."""
    require_runtime()
    evidence=dict(protocol=PROTOCOL, rdkit=rdBase.rdkitVersion,
                  selection=receptor['selection'], checks={}, coordinate_changes=False,
                  atom_index_convention='ligand input order and receptor PDB parser order, zero based')
    flags=dict.fromkeys(KEYS)
    if mol.GetNumConformers()==0:
        evidence['unavailable_reason']='no_ligand_conformer';return dict(flags=flags,evidence=evidence)
    x=np.asarray(mol.GetConformer().GetPositions(),dtype=np.float64)
    heavy=np.array([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1],dtype=int)
    if not len(heavy) or not np.isfinite(x).all():
        evidence['unavailable_reason']='no_heavy_atoms_or_nonfinite_ligand_coordinates'
        return dict(flags=flags,evidence=evidence)
    y=receptor['xyz']; tree=receptor['tree']; receptor_ids=receptor['original_indices']
    hx=x[heavy]; nearest=None
    if tree is not None:
        distances, idx=tree.query(hx,k=1);i=int(np.argmin(distances));j=int(idx[i])
        nearest=dict(ligand_atom_index=int(heavy[i]), receptor_atom_index=int(receptor_ids[j]),
                     distance_A=float(distances[i]))
    flags[KEYS[0]]=bool(nearest is not None and nearest['distance_A']<=5.0)
    evidence['checks'][KEYS[0]]=dict(assessable=True, nearest_pair=nearest, passed=flags[KEYS[0]])

    nearby=sorted({j for neighbours in tree.query_ball_point(hx,6.0) for j in neighbours}) if tree is not None else []
    clashes=[];extreme=None
    if nearby:
        d=np.linalg.norm(hx[:,None,:]-y[nearby][None,:,:],axis=-1)
        rl=np.array([Chem.GetPeriodicTable().GetRvdw(mol.GetAtomWithIdx(int(i)).GetAtomicNum()) for i in heavy])
        sums=rl[:,None]+receptor['radii'][nearby][None,:];ratio=d/sums
        def pair(i,j):
            return dict(ligand_atom_index=int(heavy[i]),receptor_atom_index=int(receptor_ids[nearby[j]]),
                        distance_A=float(d[i,j]),summed_vdw_radii_A=float(sums[i,j]),radius_ratio=float(ratio[i,j]))
        clashes=[pair(int(i),int(j)) for i,j in zip(*np.where(ratio<0.75))]
        extreme=pair(*np.unravel_index(ratio.argmin(),ratio.shape))
    flags[KEYS[1]]=not clashes
    evidence['checks'][KEYS[1]]=dict(assessable=True,neighbourhood_receptor_atoms=len(nearby),
        clash_pairs=clashes,clash_pair_count=len(clashes),most_extreme_pair=extreme,passed=flags[KEYS[1]])

    near_shape=sorted({j for neighbours in tree.query_ball_point(x,4.8) for j in neighbours}) if tree is not None else []
    overlap=0.0
    if near_shape:
        shape=atom_subset(receptor['mol'],near_shape)
        overlap=float(ShapeTverskyIndex(mol,shape,alpha=1.,beta=0.,vdwScale=.8,ignoreHs=True,
            gridSpacing=.5,bitsPerPoint=DataStructs.DiscreteValueType.TWOBITVALUE,stepSize=.25,maxLayers=-1))
    if np.isfinite(overlap):
        flags[KEYS[2]]=bool(overlap<=.075)
        evidence['checks'][KEYS[2]]=dict(assessable=True,neighbourhood_receptor_atoms=len(near_shape),
            overlap=overlap,passed=flags[KEYS[2]])
    else:
        evidence['checks'][KEYS[2]]=dict(assessable=False,neighbourhood_receptor_atoms=len(near_shape),
            overlap=None,passed=None,unavailable_reason='nonfinite_shape_overlap')
    assert np.array_equal(x,mol.GetConformer().GetPositions())
    return dict(flags=flags,evidence=evidence)
