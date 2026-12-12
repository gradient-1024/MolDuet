"""Audited LMDB pools, identity-balanced deterministic batches and native interpolation.

Batch requests carry their own CPU RNG seed. Prefetch/worker count cannot move
the scientific sampling cursor; checkpoint recovery resumes at an update index.
"""
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import json
import random
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import Dataset, Sampler
from dualflow.model import ROOT, CATS, split_branches
from pocket_frame import pocket_frame, into_frame
from dualflow.joint_prior import correlate


@contextmanager
def cpu_seed(seed):
    py, numpy = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        random.seed(int(seed))
        np.random.seed(int(seed) % 2**32)
        try:
            yield
        finally:
            random.setstate(py)
            np.random.set_state(numpy)


def rows(path):
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            yield json.loads(line)


class Pools:
    def __init__(self, root, split='train', clean=True):
        assert split in ('train', 'val')
        self.root, self.split = Path(root), split
        indices = (np.load(self.root / 'val_pretraining_clean.npy')
                   if split == 'val' and clean else
                   np.load(self.root / 'splits.npz')['idx_' + split])
        allowed = set(map(int, indices))
        self.singles = [{'indices': [r['index']], 'identity': r['identity'],
                         'record_id': r['path']} for r in rows(self.root / 'records.jsonl')
                        if r['index'] in allowed and r['split'] == split]
        pair_path = 'pairs_val_pretraining_clean.jsonl' if split == 'val' and clean else 'pairs.jsonl'
        self.pairs = [r for r in rows(self.root / pair_path) if r['split'] == split]
        assert len(self.singles) == len(allowed)
        # A clean pair may use an endpoint absent from the stricter single clean
        # panel only if the source audit allowed it; current release excludes this.
        assert all(set(p['indices']) <= allowed for p in self.pairs)
        self.groups = {}
        for kind in ('single', 'pair'):
            group = defaultdict(list)
            for i, row in enumerate(self.records(kind)):
                group[row['identity']].append(i)
            self.groups[kind] = [group[key] for key in sorted(group)]

    def records(self, kind):
        return self.singles if kind == 'single' else self.pairs


def task_kind(stage, step):
    return 'single' if stage == 1 or (stage == 3 and step % 3 != 2) else 'pair'


def planned_rows(pools, kind, step, seed, batch_size, rank=0, world_size=1):
    """Uniform parent identities, then uniform eligible endpoints/pairs."""
    rng = np.random.default_rng([seed, step, 100 if kind == 'single' else 200])
    groups = pools.groups[kind]
    ids = rng.choice(len(groups), batch_size * world_size, replace=False)
    selected = [int(rng.choice(groups[i])) for i in ids]
    return selected[rank * batch_size:(rank + 1) * batch_size]


class BatchPlan(Sampler):
    def __init__(self, pools, stage, start, stop, seed, batch_size, rank=0, world_size=1):
        self.pools, self.stage, self.start, self.stop = pools, stage, start, stop
        self.seed, self.batch_size, self.rank, self.world_size = seed, batch_size, rank, world_size

    def __iter__(self):
        for step in range(self.start, self.stop):
            kind = task_kind(self.stage, step)
            selected = planned_rows(self.pools, kind, step, self.seed, self.batch_size,
                                    self.rank, self.world_size)
            batch_seed = int(np.random.SeedSequence([self.seed, step, self.rank, 777]).generate_state(1)[0])
            yield [(kind, i, batch_seed, step) for i in selected]

    def __len__(self):
        return self.stop - self.start


class Records(Dataset):
    def __init__(self, pools):
        self.pools = pools
        self.native = None

    def __len__(self):
        return len(self.pools.singles) + len(self.pools.pairs)

    def __getitem__(self, request):
        from flowr.data.dataset import PocketComplexLMDBDataset
        if self.native is None:
            if not (self.pools.root / 'data.mdb').is_file():
                raise FileNotFoundError(
                    f'Training structures are missing from {self.pools.root}. '
                    'Extract both training_metadata.zip and training_structures.zip '
                    'to the same data directory; see docs/TRAINING_DATA.md.')
            self.native = PocketComplexLMDBDataset(str(self.pools.root),
                remove_hs=True, remove_aromaticity=True)
        kind, index, seed, step = request
        row = self.pools.records(kind)[index]
        try:
            complexes = [self.native[i] for i in row['indices']]
        except KeyError as error:
            raise KeyError(
                f"Unavailable training structure for {row['record_id']}, "
                f"original endpoint indices {row['indices']}. The released LMDB "
                'contains all formal paired training and clean-validation endpoints; '
                'unused single-only records are not included. '
                'Run scripts/check_training_data.py; see docs/TRAINING_DATA.md.'
            ) from error
        return dict(complexes=complexes, kind=kind,
                    seed=seed, step=step, identity=row['identity'], record_id=row['record_id'])


def make_interpolant(training=True):
    from flowr.data.interpolate import GeometricNoiseSampler, GeometricInterpolant
    noise = GeometricNoiseSampler(15, 5, 8, coord_noise='gaussian',
                                  type_noise='uniform-sample', bond_noise='uniform-sample', zero_com=True)
    return GeometricInterpolant(noise, coord_interpolation='linear', type_interpolation='unmask',
        bond_interpolation='unmask', coord_noise_std=.3 if training else 0.,
        # StandardNoiseSchedule does NOT multiply coord_noise_std. A constant
        # schedule with scale zero is the explicit no-augmentation validation path.
        coord_noise_schedule='constant_decay', time_alpha=1.8, time_beta=1.,
        fixed_time=None if training else .9, dataset='spindr', permutation_alignment=True)


def permute_prior_mol(mol, order):
    """Gather every prior field in the same new-index -> old-index convention.

    Native GeometricMol.permute relabels edge endpoints in the inverse
    convention for non-self-inverse permutations. Keep upstream untouched;
    implement the declared dual coupling explicitly on its dense adjacency.
    """
    order = torch.as_tensor(order, dtype=torch.long)
    n = len(order)
    adjacency = mol.adjacency[order][:, order]
    edges = torch.ones(n, n).nonzero()
    return mol._copy_with(coords=mol.coords[order], atomics=mol.atomics[order],
        charges=mol.charges[order], bond_indices=edges,
        bond_types=adjacency[edges[:, 0], edges[:, 1]])


def common_permutation(priors, targets):
    """One assignment in two independent coordinate frames; endpoints untouched."""
    costs = [torch.cdist(t.coords.double(), p.coords.double()).square()
             for p, t in zip(priors, targets)]
    _, order = linear_sum_assignment(torch.stack(costs).mean(0).cpu().numpy())
    return [permute_prior_mol(p, order) for p in priors], order


def pair_interpolate(interpolant, targets, fixed_time=None):
    priors, interps, orders, times = [], [], [], []
    for pair in targets:
        for key in ('atomics', 'charges', 'adjacency'):
            assert torch.equal(getattr(pair[0], key), getattr(pair[1], key)), key
        n = len(pair[0])
        p0, p1 = [interpolant.prior_sampler.sample_molecule(n, symmetrize=True)
                  for _ in range(2)]
        # Exactly one chemical prior; the second draw contributes coordinates only.
        x0, x1 = correlate(p0.coords, p1.coords)
        p0 = p0._copy_with(coords=x0)
        p1 = p0._copy_with(coords=x1)
        pair_prior, order = common_permutation([p0, p1], pair)
        t = (float(interpolant.time_dist.sample(())) if fixed_time is None else float(fixed_time))
        left = interpolant._interpolate_mol(pair_prior[0], pair[0], t, t)
        mean = (1 - t) * pair_prior[1].coords + t * pair[1].coords
        right = left._copy_with(coords=mean + interpolant.noise_scheduler.sample_noise(mean, torch.tensor(t)))
        priors.append(pair_prior)
        interps.append([left, right])
        orders.append(order.tolist())
        times.append(t)
    return priors, interps, torch.tensor(times), orders


def single_interpolate(interpolant, targets):
    """De novo prior with zero COM at each molecule's true size, then padding.

    Retain the native interpolation/noise/time distribution. Use the same
    explicit all-field permutation as the paired path, rather than relying on
    upstream's differently oriented adjacency relabelling. Sampling M points,
    centring over M and truncating to n is deliberately forbidden here.
    """
    assert not interpolant.split_continuous_discrete_time
    assert not interpolant.virtual_atom_p and not interpolant.sample_mol_sizes
    prior = [interpolant.prior_sampler.sample_molecule(len(mol), symmetrize=True)
             for mol in targets]
    prior = [common_permutation([p], [target])[0][0] for p, target in zip(prior, targets)]
    t = (torch.full((len(targets),), float(interpolant.fixed_time))
         if interpolant.fixed_time is not None else interpolant.time_dist.sample((len(targets),)))
    interp = [interpolant._interpolate_mol(p, target, float(time), float(time))
              for p, target, time in zip(prior, targets, t)]
    return prior, interp, t


def mol_batch(mols):
    from flowr.util.molrepr import GeometricMolBatch
    batch = GeometricMolBatch.from_list(mols)
    result = {key: getattr(batch, 'adjacency' if key == 'bonds' else key).float()
              for key in ('coords', 'atomics', 'charges', 'bonds')}
    # Match native _batch_to_dict: GeometricMolBatch.mask itself is float,
    # but the checkpoint's size embedding requires integer count indices.
    result['mask'] = batch.mask.long()
    return result


class Collate:
    def __init__(self, training=True, fixed_time=None):
        self.training = training
        if fixed_time is not None and (training or not 0 <= fixed_time <= 1):
            raise ValueError('Fixed time override is for validation in [0,1] only')
        self.fixed_time = .9 if fixed_time is None else float(fixed_time)

    def __call__(self, items):
        from flowr.scriptutil import complex_transform, _build_vocab, _build_vocab_charges
        from flowr.util.pocket import PocketComplexBatch
        from flowr.models.mol_builder import MolBuilder
        seed, step, kind = (items[0][key] for key in ('seed', 'step', 'kind'))
        assert all((x['seed'], x['step'], x['kind']) == (seed, step, kind) for x in items)
        count = 1 if kind == 'single' else 2
        vocab, charges = _build_vocab(), _build_vocab_charges()
        builder = MolBuilder(vocab, charges, pocket_noise='fix', n_workers=1, ligand_valence_repair=False)
        systems = [complex_transform(c, vocab, charges, 5, coord_std=1., pocket_noise='fix')
                   for item in items for c in item['complexes']]
        batch = PocketComplexBatch(systems)
        full = {k: getattr(batch, 'adjacency' if k == 'bonds' else k)(state='holo')
                for k in ('coords', 'atomics', 'charges', 'bonds', 'atom_names', 'res_names',
                          'lig_mask', 'pocket_mask')}
        full['mask'] = batch.mask
        # Match native _complex_batch_to_dict at the tensor boundary.
        full = {k: v.float() if k in ('coords', *CATS) else v.long() for k, v in full.items()}
        ligand, pocket = builder.extract_ligand_from_complex(full), builder.extract_pocket_from_complex(full)
        frame = pocket_frame(pocket['coords'], pocket['mask'])
        ligand['coords'] = into_frame(ligand['coords'], frame, ligand['mask'])
        pocket['coords'] = into_frame(pocket['coords'], frame, pocket['mask'])
        # Retain native chemistry/atom ordering, canonicalize geometry once.
        targets = [s.ligand._copy_with(coords=ligand['coords'][i, :len(s.ligand)])
                   for i, s in enumerate(systems)]
        interpolant = make_interpolant(self.training)
        if not self.training:
            interpolant.fixed_time = self.fixed_time
        with cpu_seed(seed):
            if count == 1:
                prior, interp, times = single_interpolate(interpolant, targets)
                orders = None
            else:
                pair_targets = [targets[i:i + 2] for i in range(0, len(targets), 2)]
                prior, interp, times, orders = pair_interpolate(interpolant, pair_targets,
                    None if self.training else self.fixed_time)
                prior, interp = [m for p in prior for m in p], [m for p in interp for m in p]
        data = split_branches(ligand, count)
        pockets = split_branches(pocket, count)
        result = dict(prior=split_branches(mol_batch(prior), count), data=data,
            interpolated=split_branches(mol_batch(interp), count), pockets=pockets,
            times=[times, times.clone(), torch.zeros_like(times)], kind=kind, step=step,
            identities=[x['identity'] for x in items], records=[x['record_id'] for x in items],
            permutations=orders)
        for branches in (result['data'], result['prior'], result['interpolated']):
            if count == 2:
                assert all(torch.equal(branches[0][k], branches[1][k]) for k in (*CATS, 'mask'))
        return result


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_device(v, device) for v in value]
    return value
