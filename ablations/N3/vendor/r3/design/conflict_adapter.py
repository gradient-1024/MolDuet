"""FLOWR scalar shared/private adapters, behavior version 2.

This module does not replace the native generator, losses or sampler. Tensor axes
are B, two targets, ligand atoms. The same parameters serve both target branches.

``shared`` means an identical residual at both targets; ``private`` means a
zero-mean, target-antisymmetric residual. Neither means statistical independence.
The sigmoid is a learned mixing gate, not a calibrated physical conflict
probability. All parameter names/shapes remain compatible with version 1, but
the behavior is different: checkpoint callers must bind BEHAVIOR_VERSION and
must not silently resume an earlier behavior version.
"""
import math
import torch
from torch import nn

BEHAVIOR_VERSION = 2


class ConflictAdapter(nn.Module):
    behavior_version = BEHAVIOR_VERSION

    def __init__(self, native_dim=384, native_edge_dim=128, width=128, heads=8):
        super().__init__()
        assert width % heads == 0
        self.width, self.heads = width, heads
        self.norm = nn.LayerNorm(native_dim)
        self.register_buffer('rbf_centers', torch.linspace(0, 12, 32))
        self.register_buffer('frequencies', 2.0 ** torch.arange(8))
        self.neighbor_chem = nn.Linear(23, 32, bias=False)
        self.chem = nn.Sequential(nn.Linear(23 + 32 * 5 + 16, width), nn.SiLU(), nn.Linear(width, width))
        self.edge = nn.Sequential(nn.Linear(native_edge_dim + 32 + 5 + 1 + 16, width), nn.SiLU(), nn.Linear(width, width))
        self.query = nn.Linear(width + native_dim * 2, width)
        self.key_node = nn.Linear(native_dim + width, width)
        self.value_node = nn.Linear(native_dim + width, width)
        self.key_edge = nn.Linear(width, width, bias=False)
        self.value_edge = nn.Linear(width, width, bias=False)
        self.conflict = nn.Sequential(nn.Linear(width * 4, width), nn.SiLU(), nn.Linear(width, 1))
        self.shared = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width))
        self.private = nn.Sequential(nn.Linear(width + native_dim, width, bias=False), nn.SiLU(), nn.Linear(width, width, bias=False))
        self.output = nn.Linear(width, native_dim, bias=False)
        nn.init.zeros_(self.output.weight)

    def private_contrast(self, branch_context):
        """Nonlinear, common-context-conditioned antisymmetric contrast.

        Center full-context outputs, not +/- centered inputs. The latter would
        collapse bias-free Linear-SiLU-Linear to a linear map for two branches.
        """
        candidates = self.private(branch_context)
        return .5 * (candidates[:, 0] - candidates[:, 1])

    def forward(self, h, edges, coords, chemistry, bonds, time, mask):
        b, two, n, d = h.shape
        assert two == 2 and mask.shape == (b, n)
        assert torch.all(mask.any(-1)), 'Each ligand must have at least one atom'
        te = time[:, None] * self.frequencies[None, :] * math.pi
        te = torch.cat((te.sin(), te.cos()), -1)
        valid_pairs = mask[:, :, None] & mask[:, None, :]
        # Bond channels include no-bond. No ground-truth topology is consulted.
        pair_chem = bonds * valid_pairs[..., None]
        neighbor = torch.einsum('bijk,bjd->bikd', pair_chem, self.neighbor_chem(chemistry))
        neighbor = neighbor / mask.sum(-1)[:, None, None, None]
        g = self.chem(torch.cat((chemistry, neighbor.flatten(-2), te[:, None].expand(-1,n,-1)), -1))
        hn = self.norm(h)
        mean = hn.mean(1)
        diff = (hn[:, 0] - hn[:, 1]).abs()
        q = self.query(torch.cat((g, mean, diff), -1))
        dist = torch.cdist(coords, coords)
        rbf = torch.exp(-((dist[..., None] - self.rbf_centers) / (12 / 31)) ** 2)
        self_edge = torch.eye(n, device=h.device, dtype=h.dtype)[None,None,:,:,None].expand(b,2,-1,-1,-1)
        ef = self.edge(torch.cat((edges, rbf, bonds[:,None].expand(-1,2,-1,-1,-1), self_edge,
            te[:,None,None,None].expand(-1,2,n,n,-1)), -1))
        node = torch.cat((hn, g[:,None].expand(-1,2,-1,-1)), -1)
        k = self.key_node(node)[:,:,None] + self.key_edge(ef)
        v = self.value_node(node)[:,:,None] + self.value_edge(ef)
        q = q.reshape(b,n,self.heads,-1)
        k = k.reshape(b,2,n,n,self.heads,-1)
        v = v.reshape(b,2,n,n,self.heads,-1)
        scores = torch.einsum('bihd,btijhd->btihj', q, k) / math.sqrt(self.width / self.heads)
        scores = scores.masked_fill(~mask[:,None,None,None,:], -torch.inf)
        attn = scores.softmax(-1)
        z = torch.einsum('btihj,btijhd->btihd', attn, v).flatten(-2)
        zm = z.mean(1)
        c = self.conflict(torch.cat((g, zm, (z[:,0]-z[:,1]).abs(), z[:,0]*z[:,1]), -1)).sigmoid()
        s = self.shared(torch.cat((g, zm), -1))
        # Use full branch context before centering the nonlinear output. Feeding
        # exactly +/-u to bias-free Linear-SiLU-Linear and then centering would
        # collapse it to a linear map, since SiLU(u) - SiLU(-u) == u.
        # Center AFTER the nonlinear MLP: centered inputs alone do not survive
        # SiLU. For exactly two targets this contrast form is antisymmetric by
        # construction, including floating-point sign symmetry.
        contrast = self.private_contrast(torch.cat((z, hn), -1))
        atom_mask = mask[..., None]
        s = s * atom_mask
        contrast = contrast * atom_mask
        p = torch.stack((contrast, -contrast), 1)

        # Decompose in the space actually added to the native network. The same
        # bias-free projection preserves zero initialization and state keys.
        shared_native = self.output(s)
        private_contrast = self.output(contrast)
        private_native = torch.stack((private_contrast, -private_contrast), 1)
        gate = c * atom_mask
        shared_delta = (1 - gate) * shared_native
        private_delta = gate[:, None] * private_native
        delta = shared_delta[:, None] + private_delta

        # Observability only: no projection, regularizer, or probability claim.
        # An arbitrary learned linear projection does not preserve hidden-space
        # orthogonality. Do not force a direction at the all-zero initialization.
        with torch.no_grad():
            inner = (shared_native[:, None] * private_native).sum(-1)
            norm_product = (shared_native.norm(dim=-1)[:, None]
                            * private_native.norm(dim=-1))
            cosine = inner / norm_product.clamp_min(torch.finfo(h.dtype).eps)
            cosine_defined = norm_product > torch.finfo(h.dtype).eps
            cosine = torch.where(cosine_defined, cosine, torch.zeros_like(cosine))
        return h + delta, {
            'mixing_gate': gate,
            'conflict': gate,  # Version-1 diagnostic name; NOT a physical label.
            'shared': s, 'private': p,
            'shared_native': shared_native, 'private_native': private_native,
            'shared_delta': shared_delta, 'private_delta': private_delta,
            'delta': delta,
            'native_inner_product': inner,
            'native_cosine': cosine,
            'native_cosine_defined': cosine_defined,
        }
