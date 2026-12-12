"""Invariant shared node/edge memory, with branch-conditioned residual feedback.

Memory persists across decoder layers within ONE prediction, not across time
steps. Local native node/edge features are never overwritten by their mean.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn


def mlp(d_in, d_hidden, d_out, *, zero_output=False):
    net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_out))
    if zero_output:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


def pair_mask(mask):
    n = mask.shape[1]
    return mask[:, :, None] & mask[:, None, :] & ~torch.eye(n, dtype=torch.bool, device=mask.device)[None]


def symmetric_edges(x):
    return (x + x.transpose(-3, -2)) * .5


VARIANTS = ('Full', 'B1', 'B2', 'B3', 'B4', 'B5', 'B7')


def pool_targets(x, variant='Full'):
    """Two-target exchange-invariant pooling which retains disagreement."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    mean, difference = x.mean(1), (x[:, 0] - x[:, 1]).abs()
    if variant == 'B7':
        mean = torch.zeros_like(mean)
        difference = torch.zeros_like(difference)
    elif variant == 'B2':
        difference = torch.zeros_like(difference)
    elif variant == 'B3':
        mean = torch.zeros_like(mean)
    return torch.cat((mean, difference), -1)


@dataclass
class GraphFeatures:
    nodes: torch.Tensor
    edges: torch.Tensor


class GraphInitializer(nn.Module):
    def __init__(self, node_dim=128, edge_dim=64):
        super().__init__()
        self.register_buffer('frequencies', 2. ** torch.arange(8))
        self.nodes = mlp(23 + 16, node_dim, node_dim)
        self.edges = mlp(5 + 2 * node_dim, edge_dim * 2, edge_dim)

    def forward(self, chemistry, bonds, time, mask):
        phase = math.pi * time[:, None] * self.frequencies
        te = torch.cat((phase.sin(), phase.cos()), -1)
        n = chemistry.shape[1]
        z = self.nodes(torch.cat((chemistry, te[:, None].expand(-1, n, -1)), -1))
        z = z * mask[..., None]
        zi, zj = z[:, :, None], z[:, None, :]
        e = self.edges(torch.cat((bonds, zi + zj, (zi - zj).abs()), -1))
        return GraphFeatures(z, symmetric_edges(e) * pair_mask(mask)[..., None])


class SharedPrivateBlock(nn.Module):
    def __init__(self, native_node_dim=384, native_edge_dim=128,
                 node_dim=128, edge_dim=64, feedback=True, variant='Full'):
        super().__init__()
        self.feedback = feedback
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.node_norm = nn.LayerNorm(native_node_dim)
        self.edge_norm = nn.LayerNorm(native_edge_dim)
        self.register_buffer('centers', torch.linspace(0., 12., 24))
        self.edge_write = mlp(native_edge_dim + 24, edge_dim * 2, edge_dim)
        self.node_write = mlp(native_node_dim + edge_dim, node_dim * 2, node_dim)
        self.shared_node_update = mlp(3 * node_dim, node_dim * 2, node_dim)
        self.shared_edge_update = mlp(3 * edge_dim + 2 * node_dim, edge_dim * 2, edge_dim)
        self.shared_node_norm = nn.LayerNorm(node_dim)
        self.shared_edge_norm = nn.LayerNorm(edge_dim)
        if feedback:
            self.node_read = mlp(native_node_dim + node_dim, node_dim, native_node_dim, zero_output=True)
            self.edge_read = mlp(native_edge_dim + edge_dim, edge_dim, native_edge_dim, zero_output=True)
            self.node_gate = nn.Linear(native_node_dim + node_dim, 1)
            self.edge_gate = nn.Linear(native_edge_dim + edge_dim, 1)
            for gate in (self.node_gate, self.edge_gate):
                nn.init.zeros_(gate.weight)
                nn.init.zeros_(gate.bias)

    def forward(self, state, nodes, edges, coords, mask):
        valid = pair_mask(mask)
        if self.variant == 'B7':
            # Algebraically remove the two zero pool inputs at both sites.
            # Private features remain in read/gate paths wherever feedback exists.
            h, e = (self.node_norm(nodes), self.edge_norm(edges)) if self.feedback else (None, None)
            zn = self.shared_node_norm(state.nodes + self.shared_node_update(state.nodes)) * mask[..., None]
            zi, zj = zn[:, :, None], zn[:, None, :]
            ze = self.shared_edge_norm(state.edges + self.shared_edge_update(
                torch.cat((state.edges, zi + zj, (zi - zj).abs()), -1)))
            ze = symmetric_edges(ze) * valid[..., None]
        else:
            h, e = self.node_norm(nodes), self.edge_norm(edges)
            distances = torch.cdist(coords, coords)
            rbf = torch.exp(-((distances[..., None] - self.centers) / .5).square())
            em = self.edge_write(torch.cat((e, rbf), -1))
            em = symmetric_edges(em) * valid[:, None, ..., None]
            # Normalize by each atom's actual neighbor count, never padded N.
            denominator = valid.sum(-1).clamp_min(1)[:, None, :, None]
            local = em.sum(3) / denominator
            nm = self.node_write(torch.cat((h, local), -1)) * mask[:, None, :, None]
            zn = self.shared_node_norm(state.nodes + self.shared_node_update(
                torch.cat((state.nodes, pool_targets(nm, self.variant)), -1))) * mask[..., None]
            zi, zj = zn[:, :, None], zn[:, None, :]
            ze = self.shared_edge_norm(state.edges + self.shared_edge_update(
                torch.cat((state.edges, pool_targets(em, self.variant), zi + zj, (zi - zj).abs()), -1)))
            ze = symmetric_edges(ze) * valid[..., None]
        state = GraphFeatures(zn, ze)
        if not self.feedback or self.variant == 'B1':
            return state, nodes, edges
        # B5 changes only read conditioning. Writes and private base features
        # still use the distinct target-conditioned features above.
        if self.variant == 'B5':
            h = h.mean(1, keepdim=True)
            e = e.mean(1, keepdim=True)
        # Compute shared reads once, then broadcast. Duplicate GEMM rows can
        # otherwise have slightly different rounding on some backends.
        branches = 1 if self.variant == 'B5' else 2
        ninput = torch.cat((h, zn[:, None].expand(-1, branches, -1, -1)), -1)
        einput = torch.cat((e, ze[:, None].expand(-1, branches, -1, -1, -1)), -1)
        ng = .5 if self.variant == 'B4' else self.node_gate(ninput).sigmoid()
        eg = .5 if self.variant == 'B4' else self.edge_gate(einput).sigmoid()
        dh = ng * self.node_read(ninput)
        de = eg * self.edge_read(einput)
        return (state, nodes + dh * mask[:, None, :, None],
                edges + symmetric_edges(de) * valid[:, None, ..., None])
