import torch
from torch import nn
class FixtureLoss:
    def __init__(self, **kwargs):
        self.options = kwargs

class FixtureLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.node = nn.Linear(384, 384)
        self.edge = nn.Linear(128, 128)
        self.coordinate = nn.Linear(384, 3)

    def forward(self, h, equis, edges, *, coords):
        h = h + .02 * self.node(h).tanh()
        edges = edges + .02 * self.edge(edges).tanh()
        coords = coords + .001 * self.coordinate(h).tanh()
        return equis, h, coords, edges, None

class FixtureNative(nn.Module):
    """Native-shaped forward hooks, 12 layers and real Full feature widths."""
    def __init__(self):
        super().__init__()
        self.loss_computer = FixtureLoss()
        self.gen = nn.Module()
        d = self.gen.ligand_dec = nn.Module()
        d.layers = nn.ModuleList([FixtureLayer() for _ in range(12)])
        d.atom_type_proj = nn.Linear(384, 15)
        d.atom_charge_proj = nn.Linear(384, 8)
        d.bond_proj = nn.Linear(128, 5)
        d.final_inv_norm = nn.LayerNorm(384)
        d.final_bond_norm = nn.LayerNorm(128)
        d.final_coord_norm = nn.LayerNorm(3)
        d.coord_out_proj = nn.Linear(384, 3)
        d.bond_refine = nn.Identity()
        self.node_input = nn.Linear(29, 384)
        self.edge_input = nn.Linear(5, 128)

    def forward(self, ligand, pocket, times, **kwargs):
        xyz = ligand['coords']
        context = pocket['coords'].mean(1, keepdim=True).expand_as(xyz)
        h = self.node_input(torch.cat((ligand['atomics'], ligand['charges'], xyz, context), -1))
        e = self.edge_input(ligand['bonds'])
        d = self.gen.ligand_dec
        for layer in d.layers:
            _, h, xyz, e, _ = layer(h, None, e, coords=xyz)
        h = d.final_inv_norm(h)
        return dict(atomics=d.atom_type_proj(h), charges=d.atom_charge_proj(h),
                    bonds=d.bond_proj(d.final_bond_norm(e)), coords=xyz)
