"""One learned chemical readout; local logits never enter its consensus."""
from copy import deepcopy
from torch import nn
import torch
from .representation import mlp, pair_mask, pool_targets, symmetric_edges


class SharedChemicalHead(nn.Module):
    def __init__(self, decoder, node_dim=128, edge_dim=64, variant='Full'):
        super().__init__()
        self.variant = variant
        native_node = decoder.atom_type_proj.in_features
        native_edge = decoder.bond_proj.in_features
        self.node_fusion = mlp(node_dim + native_node * 2, native_node, native_node, zero_output=True)
        self.edge_fusion = mlp(edge_dim + native_edge * 2, native_edge, native_edge, zero_output=True)
        # New, independently trainable heads warm-started from official SPINDR.
        self.node_norm = deepcopy(decoder.final_inv_norm)
        self.atom_head = deepcopy(decoder.atom_type_proj)
        self.charge_head = deepcopy(decoder.atom_charge_proj)
        self.bond_head = deepcopy(decoder.bond_proj)

    def forward(self, state, local_nodes, local_refined_edges, mask):
        h = local_nodes.mean(1) + self.node_fusion((state.nodes if self.variant == 'B7' else torch.cat((state.nodes, pool_targets(local_nodes, self.variant)), -1)))
        e = local_refined_edges.mean(1) + self.edge_fusion((state.edges if self.variant == 'B7' else torch.cat((state.edges, pool_targets(local_refined_edges, self.variant)), -1)))
        h = self.node_norm(h)
        return dict(atomics=self.atom_head(h) * mask[..., None],
                    charges=self.charge_head(h) * mask[..., None],
                    bonds=self.bond_head(symmetric_edges(e)) * pair_mask(mask)[..., None])
