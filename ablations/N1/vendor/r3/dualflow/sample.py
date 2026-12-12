"""One chemical trajectory and one native coordinate trajectory per target."""
import torch
import torch.nn.functional as F
from dualflow.model import CATS, probabilities, initial_condition, self_condition
from dualflow.data import make_interpolant, mol_batch, split_branches, to_device
from pocket_frame import pocket_frame, into_frame, from_frame
from dualflow.categorical_support import SUPPORT_VERSION, decoding_probabilities
from dualflow.behavior import behavior_record
from dualflow.joint_prior import correlate


def draw_prior(sizes, branches, device):
    sampler = make_interpolant(False).prior_sampler
    mols = []
    for n in sizes:
        first = sampler.sample_molecule(int(n), symmetrize=True)
        mols.append(first)
        if branches == 2:
            other = sampler.sample_molecule(int(n), symmetrize=True)
            mols.append(first._copy_with(coords=other.coords))
    priors = to_device(split_branches(mol_batch(mols), branches), device)
    if branches == 2:
        a, b = correlate(priors[0]['coords'], priors[1]['coords'])
        priors = [{**priors[0], 'coords': a}, {**priors[1], 'coords': b}]
    return priors


@torch.no_grad()
def sample(model, pockets, sizes, steps=100, prior=None, already_canonical=False,
           trace=False):
    """Generation needs only pockets and an explicit atom count, never ligand labels.

    `prior` is an optional reproducible noise fixture in canonical pocket frames.
    Categorical support, Euler guard and final prediction match native deployment.
    """
    assert len(pockets) in (1, 2) and steps > 0
    was_training = model.training
    model.eval()
    try:
        # Every operation after eval(), including frame/prior validation and
        # pocket caching, must restore the caller's mode if it fails.
        frames = None
        if not already_canonical:
            frames = [pocket_frame(p['coords'], p['mask']) for p in pockets]
            pockets = [{**p, 'coords': into_frame(p['coords'], frame, p['mask']).float()}
                       for p, frame in zip(pockets, frames)]
        device = pockets[0]['coords'].device
        prior = draw_prior(sizes, len(pockets), device) if prior is None else prior
        assert len(prior) == len(pockets)
        assert all(p['mask'].sum(-1).tolist() == list(sizes) for p in prior)
        current = [{k: v.clone() for k, v in p.items()} for p in prior]
        conditions = initial_condition(prior)
        time = torch.zeros(len(sizes), device=device)
        times = [time.clone(), time.clone(), time.clone()]
        grid = torch.linspace(0, 1, steps + 1)
        cache = model.pocket_cache(pockets)
        history = []
        integrator = model.native.integrator
        support_version = getattr(integrator, '_dualflow_support_version', None)
        assert integrator.cat_noise_euler_guard and integrator.coord_noise_level == 0
        assert integrator.type_strategy == integrator.bond_strategy == 'uniform-sample'
        for i, dt in enumerate(grid[1:] - grid[:-1]):
            predicted = probabilities(model.predict(current, pockets, times, conditions, cache))
            conditions = self_condition(predicted)
            # One call performs the only categorical draw for the whole pair.
            updated = [integrator.step(current[0], predicted[0], prior[0], times, float(dt))]
            if len(pockets) == 2:
                coords = integrator.coord_step(current[1]['coords'], predicted[1]['coords'],
                    prior[1]['mask'], times[0], float(dt))
                updated.append({**updated[0], 'coords': coords})
            current = updated
            if not all(torch.isfinite(p[k]).all() for p in current for k in ('coords', *CATS)):
                raise FloatingPointError(f'Non-finite integration state at step {i}')
            times = model.native._update_times(times, float(dt))
            if trace:
                history.append(dict(step=i + 1, time=float(times[0][0]),
                    shared_graph=all(torch.equal(current[0][k], p[k]) for p in current for k in CATS),
                    symmetric_bonds=bool(torch.equal(current[0]['bonds'], current[0]['bonds'].transpose(1, 2))),
                    pad_atoms=int(((current[0]['atomics'].argmax(-1) == 0) & prior[0]['mask'].bool()).sum()),
                    pad_charges=int(((current[0]['charges'].argmax(-1) == 0) & prior[0]['mask'].bool()).sum())))
        times = model.native._update_times(times, -1e-4)
        result = probabilities(model.predict(current, pockets, times, conditions, cache))
        if not all(torch.isfinite(p[k]).all() for p in result for k in ('coords', *CATS)):
            raise FloatingPointError('Non-finite final endpoint prediction')
        # Final argmax is a single chemical graph. Explicit no-self-bond matches
        # the native symmetrizer/decoder rather than inventing a chemical repair.
        from flowr.util.functional import symmetrize_bonds
        decode_p = (decoding_probabilities(result[0]) if support_version == SUPPORT_VERSION
                    else {key: result[0][key] for key in CATS})
        graph = {key: F.one_hot(decode_p[key].argmax(-1), result[0][key].shape[-1]).float()
                 for key in CATS}
        graph['bonds'] = symmetrize_bonds(graph['bonds'], is_one_hot=True).float()
        valid = prior[0]['mask'].bool()
        for key in ('atomics', 'charges'):
            graph[key] = torch.where(valid[..., None], graph[key], 0.)
        graph['bonds'] = torch.where((valid[:, :, None] & valid[:, None, :])[..., None],
                                     graph['bonds'], 0.)
        coordinates = [p['coords'] for p in result]
        if frames is not None:
            coordinates = [from_frame(x, frame, prior[0]['mask']) for x, frame in zip(coordinates, frames)]
        runtime_behavior = behavior_record()
        runtime_behavior['coordinate_normalization'] = model.native.compatibility_info['version']
        runtime_behavior['categorical_states'] = support_version or 'native_full_vocabulary_reference_only'
        return dict(graph=graph, coordinates=coordinates, mask=prior[0]['mask'],
                    probabilities={k: result[0][k] for k in CATS}, trajectory=history,
                    decoding_probabilities=decode_p, categorical_state_policy=support_version,
                    behavior=runtime_behavior,
                    steps=steps, forward_calls=steps + 1, final_time=float(times[0][0]),
                    valence_repair=False)
    finally:
        model.train(was_training)


def chemistry_report(model, result, pockets):
    """Audit all attempts before any filtering or repair; geometry is descriptive."""
    from rdkit import Chem
    import numpy as np
    g, mask = result['graph'], result['mask']
    builder = model.native.builder
    builder.ligand_valence_repair = False
    reports = []
    stereo_by_branch = []
    for k, coords in enumerate(result['coordinates']):
        mols = builder.mols_from_tensors(coords, g['atomics'], mask,
            bond_dists=g['bonds'], charge_dists=g['charges'], sanitise=False,
            valence_repair=False)
        branch, stereos = [], []
        for i, mol in enumerate(mols):
            entry = dict(valid=False, connected=False, error=None)
            stereo = None
            try:
                if mol is None:
                    raise ValueError('native_decode_failed')
                Chem.SanitizeMol(mol)
                radicals = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
                entry.update(valid=radicals == 0, connected=len(Chem.GetMolFrags(mol)) == 1,
                             radical_electrons=radicals, smiles=Chem.MolToSmiles(mol),
                             decoded_atoms=mol.GetNumAtoms())
                Chem.AssignStereochemistryFrom3D(mol)
                stereo = dict(atoms={str(a.GetIdx()): a.GetProp('_CIPCode') for a in mol.GetAtoms() if a.HasProp('_CIPCode')},
                              bonds={f'{b.GetBeginAtomIdx()}-{b.GetEndAtomIdx()}': str(b.GetStereo())
                                     for b in mol.GetBonds() if b.GetStereo() != Chem.BondStereo.STEREONONE})
                pt = Chem.GetPeriodicTable()
                x = mol.GetConformer().GetPositions()
                ratios = [float(np.linalg.norm(x[b.GetBeginAtomIdx()] - x[b.GetEndAtomIdx()]) /
                    (pt.GetRcovalent(b.GetBeginAtom().GetAtomicNum()) + pt.GetRcovalent(b.GetEndAtom().GetAtomicNum())))
                    for b in mol.GetBonds()]
                entry['bond_length_covalent_ratio_minmax'] = [min(ratios), max(ratios)] if ratios else None
                entry['stereo_from_geometry'] = stereo
                unassigned = [str(info.centeredOn) + ':' + str(info.type)
                              for info in Chem.FindPotentialStereo(mol)
                              if str(info.specified) != 'Specified']
                entry['unassigned_potential_stereo'] = unassigned
                if unassigned:
                    stereo = None
            except Exception as exc:
                entry['error'] = f'{type(exc).__name__}: {exc}'
            lig_x = coords[i, mask[i].bool()].float()
            pocket_x = pockets[k]['coords'][i, pockets[k]['mask'][i].bool()].float()
            distances = torch.cdist(lig_x, pocket_x)
            entry['minimum_ligand_pocket_distance_angstrom'] = float(distances.min())
            entry['ligand_pocket_pairs_below_1_angstrom'] = int((distances < 1.).sum())
            entry['predicted_atom_pad'] = int(((g['atomics'][i].argmax(-1) == 0) & mask[i].bool()).sum())
            entry['predicted_charge_pad'] = int(((g['charges'][i].argmax(-1) == 0) & mask[i].bool()).sum())
            entry['valid'] = bool(entry['valid'] and entry['predicted_atom_pad'] == 0
                and entry['predicted_charge_pad'] == 0
                and entry.get('decoded_atoms') == int(mask[i].sum()))
            branch.append(entry)
            stereos.append(stereo)
        reports.append(branch)
        stereo_by_branch.append(stereos)
    n = len(reports[0])
    both = [all(branch[i]['valid'] and branch[i]['connected'] for branch in reports) for i in range(n)]
    return dict(attempts=n, valid_connected_all_branches=sum(both), branches=reports,
        stereo_agreement=[None if any(s[i] is None for s in stereo_by_branch) else
                          all(s[i] == stereo_by_branch[0][i] for s in stereo_by_branch) for i in range(n)],
        unique_valid_graphs=len({reports[0][i].get('smiles') for i in range(n) if both[i]}),
        valence_repair=False, scope='raw chemistry and descriptive geometry; not PoseBusters or dual-target activity')
