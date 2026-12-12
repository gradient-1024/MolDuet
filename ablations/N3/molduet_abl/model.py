"""SPINDR integration without editing the upstream decoder or frozen v1 code."""
from dataclasses import dataclass
import torch
from torch import nn
from dualflow.model import CATS, interleave, split_branches, initial_condition, self_condition
from .representation import GraphInitializer, SharedPrivateBlock
from .head import SharedChemicalHead
from .objective import JointObjective


@dataclass
class JointPrediction:
    shared: dict
    coordinates: list
    auxiliary: list
    features: object

    def branches(self):
        return [dict(self.shared, coords=x) for x in self.coordinates]

    def probabilities(self):
        # Softmax is called once per common variable, never averaged over heads.
        common = {k: self.shared[k].softmax(-1) for k in CATS}
        return [dict(common, coords=x) for x in self.coordinates]


class MolDuet(nn.Module):
    def __init__(self, native, *, node_dim=128, edge_dim=64,
                 fusion_layers=(2, 5, 8), auxiliary_weight=.1, variant='Full'):
        super().__init__()
        self.native = native
        self.variant = variant
        decoder = native.gen.ligand_dec
        self.fusion_layers = tuple(fusion_layers)
        if tuple(sorted(set(self.fusion_layers))) != self.fusion_layers or not self.fusion_layers or self.fusion_layers[-1] >= len(decoder.layers) - 1:
            raise ValueError('Fusion layers must be increasing and precede the final decoder layer')
        dn = decoder.atom_type_proj.in_features
        de = decoder.bond_proj.in_features
        self.graph_init = GraphInitializer(node_dim, edge_dim)
        self.exchanges = nn.ModuleList([SharedPrivateBlock(dn, de, node_dim, edge_dim, variant=variant) for _ in fusion_layers])
        self.final_write = SharedPrivateBlock(dn, de, node_dim, edge_dim, feedback=False, variant=variant)
        self.chemical_head = SharedChemicalHead(decoder, node_dim, edge_dim, variant=variant)
        self.objective = JointObjective(type(native.loss_computer), auxiliary_weight)
        self._context = None
        self._handles = []
        for layer, exchange in zip(self.fusion_layers, self.exchanges):
            self._handles.append(decoder.layers[layer].register_forward_hook(self._hook(exchange), with_kwargs=True))
        self._handles.append(decoder.layers[-1].register_forward_hook(self._hook(self.final_write), with_kwargs=True))
        self._handles.append(decoder.final_inv_norm.register_forward_pre_hook(self._capture('nodes')))
        self._handles.append(decoder.bond_proj.register_forward_pre_hook(self._capture('refined_edges')))
        if variant == 'B7':
            from .pruning import prune_b7
            prune_b7(self)

    def _capture(self, key):
        def capture(module, args):
            if self._context is not None:
                self._context[key] = args[0]
        return capture

    def _hook(self, block):
        def hook(module, args, kwargs, result):
            if self._context is None:
                return result
            ctx = self._context
            equis, h, coords, edges, interaction = result
            b, n = ctx['mask'].shape
            source_edges = edges if edges is not None else args[2]
            x = coords if coords is not None else kwargs['coords']
            state, h, source_edges = block(ctx['state'], h.reshape(b, 2, n, -1),
                source_edges.reshape(b, 2, n, n, -1), x.reshape(b, 2, n, 3), ctx['mask'])
            ctx['state'] = state
            # Keep native equivariant channels, coordinates, and pocket contacts.
            # Later native layers turn the new local scalar features into geometry.
            return equis, h.flatten(0, 1), coords, source_edges.flatten(0, 1), interaction
        return hook

    def predict_joint(self, ligands, pockets, times, conditions, cache=None):
        if len(ligands) != 2 or len(pockets) != 2:
            raise ValueError('MolDuet v2 joint prediction requires two pockets')
        for key in (*CATS, 'mask'):
            if not torch.equal(ligands[0][key], ligands[1][key]):
                raise ValueError('Both branches must share chemical state and atom mapping: ' + key)
        mask = ligands[0]['mask'].bool()
        chemistry = torch.cat((ligands[0]['atomics'], ligands[0]['charges']), -1)
        ctx = dict(mask=mask, state=self.graph_init(chemistry, ligands[0]['bonds'], times[0], mask))
        self._context = ctx
        kwargs = {} if cache is None else dict(pocket_equis=cache[0], pocket_invs=cache[1])
        try:
            raw = self.native(interleave(ligands), interleave(pockets), [t.repeat_interleave(2) for t in times],
                              cond_batch=interleave(conditions), training=self.training, **kwargs)
            auxiliary = split_branches(raw, 2)
            b, n = mask.shape
            common = self.chemical_head(ctx['state'], ctx['nodes'].reshape(b, 2, n, -1),
                                       ctx['refined_edges'].reshape(b, 2, n, n, -1), mask)
            return JointPrediction(common, [p['coords'] for p in auxiliary], auxiliary, ctx['state'])
        finally:
            # No state crosses calls, self-conditioning passes, or sample steps.
            self._context = None

    def predict(self, *args, **kwargs):
        return self.predict_joint(*args, **kwargs).branches()

    def predict_probabilities(self, *args, **kwargs):
        return self.predict_joint(*args, **kwargs).probabilities()

    def pocket_cache(self, pockets):
        p = interleave(pockets)
        return self.native.gen.get_pocket_encoding(p['coords'], p['atom_names'],
            pocket_atom_charges=p['charges'].argmax(-1), pocket_bond_types=p['bonds'].argmax(-1),
            pocket_res_types=p['res_names'], pocket_atom_mask=p['mask'])

    def forward(self, batch, use_self_condition=None):
        conditions = initial_condition(batch['prior'])
        if use_self_condition is None:
            use_self_condition = self.training and bool(torch.rand((), device=batch['times'][0].device) < .5)
        if use_self_condition:
            with torch.no_grad():
                conditions = self_condition(self.predict_probabilities(batch['interpolated'], batch['pockets'], batch['times'], conditions))
        result = self.predict_joint(batch['interpolated'], batch['pockets'], batch['times'], conditions)
        return self.objective(result, batch)

    def set_trainable(self, mode):
        if mode not in ('adapter', 'tail', 'full'):
            raise ValueError(mode)
        self.requires_grad_(True)
        self.native.requires_grad_(False)
        if mode == 'full':
            self.native.gen.requires_grad_(True)
        elif mode == 'tail':
            decoder = self.native.gen.ligand_dec
            for layer in list(decoder.layers)[9:]:
                layer.requires_grad_(True)
            for name in ('final_coord_norm', 'final_inv_norm', 'final_bond_norm', 'coord_out_proj',
                         'atom_type_proj', 'atom_charge_proj', 'bond_refine', 'bond_proj'):
                getattr(decoder, name).requires_grad_(True)
        return [name for name, p in self.named_parameters() if p.requires_grad]
