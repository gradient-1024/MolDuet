"""Frozen FLOWR.root with symmetric layerwise mean; no learned added module."""
import torch
from torch import nn
from types import MethodType
from dualflow.model import CATS,interleave,split_branches
from .layer import mean_forward

class SimpleFusion(nn.Module):
    def __init__(self,native):
        super().__init__();self.native=native;self.variant='SimpleFusion';self._active=False
        self.native.requires_grad_(False)
        decoder=native.gen.ligand_dec;assert len(decoder.layers)==12
        self._original=[]
        for layer in decoder.layers:
            original=layer.forward;self._original.append(original)
            def forward(module,*args,_original=original,**kwargs):
                return mean_forward(module,*args,**kwargs) if self._active else _original(*args,**kwargs)
            layer.forward=MethodType(forward,layer)

    def pocket_cache(self,pockets):
        p=interleave(pockets)
        return self.native.gen.get_pocket_encoding(p['coords'],p['atom_names'],pocket_atom_charges=p['charges'].argmax(-1),pocket_bond_types=p['bonds'].argmax(-1),pocket_res_types=p['res_names'],pocket_atom_mask=p['mask'])

    def predict_probabilities(self,ligands,pockets,times,conditions,cache=None):
        assert len(ligands)==len(pockets)==len(conditions)==2 and not self._active
        for key in (*CATS,'mask','coords'):assert torch.equal(ligands[0][key],ligands[1][key]),key
        for key in ('coords','atomics','bonds'):assert torch.equal(conditions[0][key],conditions[1][key]),key
        self._active=True
        try:
            kwargs={} if cache is None else dict(pocket_equis=cache[0],pocket_invs=cache[1])
            raw=self.native(interleave(ligands),interleave(pockets),[t.repeat_interleave(2) for t in times],cond_batch=interleave(conditions),training=False,**kwargs)
            a,b=split_branches(raw,2)
            common={k:((a[k]+b[k])*.5).softmax(-1) for k in CATS}
            xyz=(a['coords']+b['coords'])*.5
            return [dict(common,coords=xyz),dict(common,coords=xyz)]
        finally:self._active=False
