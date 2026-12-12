"""End-only fusion: shared backbone, independent coordinate paths, common graph."""
from dataclasses import dataclass
from copy import deepcopy
import torch
from torch import nn
from dualflow.model import CATS,interleave,split_branches,initial_condition,self_condition
from .objective import JointObjective
from .representation import mlp,pair_mask,symmetric_edges

def symmetric_pool(x):
    return torch.cat((x.mean(1),(x[:,0]-x[:,1]).abs()),-1)

class EndChemicalHead(nn.Module):
    def __init__(self,decoder,node_hidden,edge_hidden):
        super().__init__();dn=decoder.atom_type_proj.in_features;de=decoder.bond_proj.in_features
        self.node_fusion=mlp(2*dn,node_hidden,dn,zero_output=True)
        self.edge_fusion=mlp(2*de,edge_hidden,de,zero_output=True)
        self.node_norm=deepcopy(decoder.final_inv_norm)
        self.atom_head=deepcopy(decoder.atom_type_proj);self.charge_head=deepcopy(decoder.atom_charge_proj)
        self.bond_head=deepcopy(decoder.bond_proj)
    def forward(self,nodes,edges,mask):
        h=self.node_norm(nodes.mean(1)+self.node_fusion(symmetric_pool(nodes)))
        e=edges.mean(1)+self.edge_fusion(symmetric_pool(edges))
        return dict(atomics=self.atom_head(h)*mask[...,None],charges=self.charge_head(h)*mask[...,None],bonds=self.bond_head(symmetric_edges(e))*pair_mask(mask)[...,None])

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
    def __init__(self,native,*,node_hidden=1928,edge_hidden=768,auxiliary_weight=.1,variant='LateFusion'):
        super().__init__();self.native=native;self.variant=variant
        decoder=native.gen.ligand_dec
        self.chemical_head=EndChemicalHead(decoder,node_hidden,edge_hidden)
        self.objective=JointObjective(type(native.loss_computer),auxiliary_weight)
        self._context=None
        self._handles=[decoder.final_inv_norm.register_forward_pre_hook(self._capture('nodes')),decoder.bond_proj.register_forward_pre_hook(self._capture('refined_edges'))]

    def _capture(self, key):
        def capture(module, args):
            if self._context is not None:
                self._context[key] = args[0]
        return capture


    def predict_joint(self, ligands, pockets, times, conditions, cache=None):
        if len(ligands) != 2 or len(pockets) != 2:
            raise ValueError('MolDuet v2 joint prediction requires two pockets')
        for key in (*CATS, 'mask'):
            if not torch.equal(ligands[0][key], ligands[1][key]):
                raise ValueError('Both branches must share chemical state and atom mapping: ' + key)
        mask = ligands[0]['mask'].bool()
        ctx=dict(mask=mask)
        self._context = ctx
        kwargs = {} if cache is None else dict(pocket_equis=cache[0], pocket_invs=cache[1])
        try:
            raw = self.native(interleave(ligands), interleave(pockets), [t.repeat_interleave(2) for t in times],
                              cond_batch=interleave(conditions), training=self.training, **kwargs)
            auxiliary = split_branches(raw, 2)
            b, n = mask.shape
            common = self.chemical_head(ctx['nodes'].reshape(b, 2, n, -1),
                                       ctx['refined_edges'].reshape(b, 2, n, n, -1), mask)
            return JointPrediction(common, [p['coords'] for p in auxiliary], auxiliary, None)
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

