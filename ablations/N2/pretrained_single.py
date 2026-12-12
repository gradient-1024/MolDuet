"""Portable no-adapter model; the class body matches the formal Unadapted source."""
import torch
from torch import nn
from dualflow.model import load_native, interleave, split_branches
from molduet_ablation.sampling import sample_request

class PretrainedSingle(nn.Module):
    variant='ST' # Dispatches the existing audited one-pocket sampler, not its trained model.
    def __init__(self,native):
        super().__init__();self.native=native
    def predict(self,ligands,pockets,times,conditions,cache=None):
        assert len(ligands)==len(pockets)==len(conditions)==1
        kw={} if cache is None else dict(pocket_equis=cache[0],pocket_invs=cache[1])
        out=self.native(interleave(ligands),interleave(pockets),times,
            cond_batch=interleave(conditions),training=self.training,**kw)
        return split_branches(out,1)
    def pocket_cache(self,pockets):
        assert len(pockets)==1
        p=pockets[0]
        return self.native.gen.get_pocket_encoding(p['coords'],p['atom_names'],
            pocket_atom_charges=p['charges'].argmax(-1),pocket_bond_types=p['bonds'].argmax(-1),
            pocket_res_types=p['res_names'],pocket_atom_mask=p['mask'])

def load_pretrained(checkpoint, device):
    native, *_ = load_native(checkpoint)
    native.builder.n_workers = 1
    original = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    assert native.state_dict().keys() == original.keys()
    assert all(torch.equal(v.cpu(), original[k]) for k, v in native.state_dict().items())
    return PretrainedSingle(native).to(device).eval().requires_grad_(False)
