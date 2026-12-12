"""Shared native generator with scalar adapters at decoder layers 3, 6 and 9."""
from contextlib import contextmanager
from pathlib import Path
import sys
import torch
from torch import nn

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'release_assets.json').is_file())
sys.path.insert(0, str(ROOT / 'upstream/flowr_root'))
sys.path.insert(0, str(PACKAGE_ROOT / 'design'))
from conflict_adapter import ConflictAdapter
from dualflow.native_compat import install_native_compat
from dualflow.categorical_support import install_categorical_support
from training_objective import (DualTargetObjective, LOSS_CONFIG, EXPECTED_TERMS,
                                consensus_log_probabilities, make_native_loss_computer)

CATS = ('atomics', 'charges', 'bonds')


def load_native(checkpoint, *, compatibility=True, categorical_support=True):
    from flowr.gen.generate_from_pdb import get_args
    from flowr.scriptutil import load_model
    from flowr.models.losses import LossComputer
    argv = sys.argv
    try:
        sys.argv = ['dualflow', '--ckpt_path', str(checkpoint), '--arch', 'pocket',
                    '--gpus', '1', '--pocket_type', 'holo']
        args = get_args()
    finally:
        sys.argv = argv
    # load_model overwrites checkpoint loss weights with CLI values, including
    # absent/None defaults. Supply the audited recipe explicitly at this boundary.
    for key, value in LOSS_CONFIG.items():
        setattr(args, key, value)
    args.ligand_valence_repair = False
    native, hp, vocab, charges, *_ = load_model(args)
    native.loss_computer = make_native_loss_computer(LossComputer)
    native.integrator.cat_noise_euler_guard = True
    assert not native.inpainting_mode and not native.graph_inpainting
    assert native.self_condition_mode == 'stacking' and not native.sc_charges
    assert native.sc_recycle_steps == 1 and native.coord_scale == 1.0
    native.compatibility_info = (install_native_compat(native) if compatibility else
                                 {'version': 'unmodified_reference_only', 'count': 0})
    native.support_info = (install_categorical_support(native.integrator) if categorical_support else
                           {'version': 'native_full_vocabulary_reference_only'})
    return native, hp, vocab, charges


def interleave(branches):
    # External pocket pairs can have different atom counts. Native masks keep
    # these independent pockets separate after padding, never concatenated.
    result = {}
    for key in branches[0]:
        values = [d[key] for d in branches]
        if any(v.shape != values[0].shape for v in values):
            n = max(v.shape[1] for v in values)
            padded = []
            for v in values:
                shape = list(v.shape)
                shape[1] = n
                if key == 'bonds':
                    shape[2] = n
                p = v.new_zeros(shape)
                if key == 'bonds':
                    p[:, :v.shape[1], :v.shape[2]] = v
                else:
                    p[:, :v.shape[1]] = v
                padded.append(p)
            values = padded
        result[key] = torch.stack(values, 1).flatten(0, 1)
    return result


def split_branches(batch, count):
    return [{key: value[k::count] for key, value in batch.items()
             if torch.is_tensor(value)} for k in range(count)]


def probabilities(outputs):
    if len(outputs) == 1:
        common = {key: outputs[0][key].softmax(-1) for key in CATS}
    else:
        common = {key: consensus_log_probabilities(outputs[0][key], outputs[1][key]).exp()
                  for key in CATS}
    return [{**out, **common} for out in outputs]


def initial_condition(priors):
    return [{'coords': p['coords'], 'atomics': torch.zeros_like(p['atomics']),
             'bonds': torch.zeros_like(p['bonds'])} for p in priors]


def self_condition(predictions):
    return [{key: p[key].detach() for key in ('coords', 'atomics', 'bonds')}
            for p in predictions]


class DualFlow(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native
        self.adapters = nn.ModuleList([ConflictAdapter() for _ in range(3)])
        self.objective = DualTargetObjective(type(native.loss_computer))
        self._context = None
        self.adapters_enabled = True
        for index, adapter in zip((2, 5, 8), self.adapters):
            self.native.gen.ligand_dec.layers[index].register_forward_hook(
                self._hook(adapter), with_kwargs=True)

    def _hook(self, adapter):
        def hook(module, args, kwargs, result):
            if self._context is None or not self.adapters_enabled:
                return result
            chemistry, bonds, time, mask = self._context
            b, n = mask.shape
            equis, h, coords, edges_out, interaction = result
            edges = edges_out if edges_out is not None else args[2]
            x = coords if coords is not None else kwargs['coords']
            updated, _ = adapter(h.reshape(b, 2, n, -1),
                edges.reshape(b, 2, n, n, -1), x.reshape(b, 2, n, 3),
                chemistry, bonds, time, mask)
            return equis, updated.reshape_as(h), coords, edges_out, interaction
        return hook

    def predict(self, ligands, pockets, times, conditions, cache=None):
        count = len(ligands)
        assert count in (1, 2)
        if count == 2:
            for key in (*CATS, 'mask'):
                if not torch.equal(ligands[0][key], ligands[1][key]):
                    raise ValueError(f'Targets must share current {key}')
            self._context = (torch.cat([ligands[0][k] for k in ('atomics', 'charges')], -1),
                             ligands[0]['bonds'], times[0], ligands[0]['mask'].bool())
        combined_times = [t.repeat_interleave(count) for t in times]
        kwargs = {} if cache is None else dict(pocket_equis=cache[0], pocket_invs=cache[1])
        try:
            out = self.native(interleave(ligands), interleave(pockets), combined_times,
                cond_batch=interleave(conditions), training=self.training, **kwargs)
        finally:
            self._context = None
        return split_branches(out, count)

    def pocket_cache(self, pockets):
        p = interleave(pockets)
        return self.native.gen.get_pocket_encoding(p['coords'], p['atom_names'],
            pocket_atom_charges=p['charges'].argmax(-1),
            pocket_bond_types=p['bonds'].argmax(-1), pocket_res_types=p['res_names'],
            pocket_atom_mask=p['mask'])

    def forward(self, batch, use_self_condition=None):
        prior, data, interp, pockets, times = (batch[k] for k in
            ('prior', 'data', 'interpolated', 'pockets', 'times'))
        conditions = initial_condition(prior)
        if use_self_condition is None:
            use_self_condition = self.training and torch.rand((), device=times[0].device).item() < .5
        if use_self_condition:
            with torch.no_grad():
                conditions = self_condition(probabilities(self.predict(interp, pockets, times, conditions)))
        out = self.predict(interp, pockets, times, conditions)
        if len(out) == 2:
            objective = self.objective(data, out, pockets, times=times,
                                       interpolated=interp, prior=prior)
            return {'loss': objective['total'], 'terms': objective['terms']}
        terms = self.native.loss_computer.compute_losses(data[0], interp[0], out[0],
            prior=prior[0], times=times, pocket_data=pockets[0], inpaint_mode=False)
        assert set(terms) == EXPECTED_TERMS
        if not all(torch.isfinite(v).all() for v in terms.values()):
            raise FloatingPointError('Non-finite native single-target loss')
        return {'loss': sum(terms.values()), 'terms': terms}

    def set_trainable(self, mode):
        """Explicit phase boundary; never thaw weights based on elapsed steps."""
        assert mode in ('adapter', 'tail', 'full')
        self.requires_grad_(False)
        self.adapters.requires_grad_(True)
        if mode == 'full':
            self.native.gen.requires_grad_(True)
        elif mode == 'tail':
            # Layers 10--12 plus their final readout; embedding/pocket encoder frozen.
            for name, p in self.native.gen.named_parameters():
                if name.startswith('ligand_dec.layers.'):
                    if int(name.split('.')[2]) >= 9:
                        p.requires_grad_(True)
                elif name.startswith('ligand_dec.') and name.split('.')[1] in (
                        'final_coord_norm', 'final_inv_norm', 'final_bond_norm',
                        'coord_out_proj', 'atom_type_proj', 'atom_charge_proj',
                        'bond_refine', 'bond_proj'):
                    p.requires_grad_(True)
        return [name for name, p in self.named_parameters() if p.requires_grad]

    @contextmanager
    def without_adapters(self):
        previous = self.adapters_enabled
        self.adapters_enabled = False
        try:
            yield
        finally:
            self.adapters_enabled = previous
