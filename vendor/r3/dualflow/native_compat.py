"""Instance-local FLOWR compatibility fixes; upstream files/parameters stay intact.

The released pocket `_CoordNorm` reduces over padded equivariant vectors before
masking its output. Time embeddings and masked-query attention make those vectors
nonzero. This adapter masks the reduction, including the centre if requested.
It deliberately changes padded inference, so prior acceptance is not a quality
certificate for models loaded with this compatibility revision.
"""
from types import MethodType
import torch


COMPAT_VERSION = 'masked_coordnorm_v1'
UPSTREAM_TYPE = 'flowr.models.pocket_util._CoordNorm'


def _require(condition, message):
    # Avoid a host/device synchronization in every layer of every Euler step.
    # An invalid CUDA mask is a fatal contract error and must abort that process.
    if condition.device.type == 'cuda':
        torch._assert_async(condition, message)
    elif not bool(condition):
        raise ValueError(message)


def masked_coordnorm_forward(self, coord_sets, node_mask):
    """Normalize [B,N,3,D] using only real nodes, with zero padding gradients."""
    if coord_sets.ndim != 4 or coord_sets.shape[2] != 3:
        raise ValueError('Coordinate sets must have shape [B,N,3,D]')
    if node_mask.shape != coord_sets.shape[:2]:
        raise ValueError('Node mask must have shape [B,N]')
    if node_mask.device != coord_sets.device:
        raise ValueError('Coordinates and node mask must share a device')
    if coord_sets.shape[-1] != self.d_equi:
        raise ValueError('Coordinate channel dimension does not match _CoordNorm')
    _require(((node_mask == 0) | (node_mask == 1)).all(),
             'Node mask must contain only zero and one')
    counts = node_mask.sum(-1).reshape(-1, 1, 1, 1)
    _require((counts > 0).all(), 'Each coordinate set needs at least one real node')
    valid = node_mask.bool().unsqueeze(-1).unsqueeze(-1)
    # where, rather than multiplication, also prevents nonfinite masked values
    # from contaminating reductions and gives identically zero padding gradients.
    real = torch.where(valid, coord_sets, 0.)
    if self.zero_com:
        # Native smolF.zero_com expects [...,N,3], whereas this class receives
        # [B,N,3,D]. Reduce the actual node axis explicitly.
        centre = real.sum(dim=1, keepdim=True) / counts
        real = torch.where(valid, real - centre, 0.)
    lengths = torch.linalg.vector_norm(real, dim=2, keepdim=True)
    mean_length = lengths.sum(dim=1, keepdim=True) / counts
    return (real * self.set_weights) / (mean_length + self.eps)


def install_native_compat(native):
    """Patch only matching instances; preserve state keys, tensors and classes.

    Call after loading each checkpoint and before caching pocket encodings.
    Installation is idempotent. Its returned metadata belongs in run/checkpoint
    provenance; it is not a tensor and adds nothing to state_dict().
    """
    patched, already = [], []
    for name, module in native.named_modules():
        qualified = type(module).__module__ + '.' + type(module).__name__
        if qualified != UPSTREAM_TYPE:
            continue
        marker = getattr(module, '_dualflow_coordnorm_compat', None)
        if marker == COMPAT_VERSION:
            already.append(name)
            continue
        if marker is not None:
            raise RuntimeError('A different _CoordNorm compatibility version is installed')
        if tuple(module.set_weights.shape) != (1, 1, 1, module.d_equi):
            raise RuntimeError('Unsupported upstream _CoordNorm parameter layout')
        module.forward = MethodType(masked_coordnorm_forward, module)
        module._dualflow_coordnorm_compat = COMPAT_VERSION
        patched.append(name)
    if not patched and not already:
        raise RuntimeError('No supported FLOWR pocket _CoordNorm instances found')
    return {'version': COMPAT_VERSION, 'upstream_type': UPSTREAM_TYPE,
            'upstream_source_modified': False, 'parameter_layout_changed': False,
            'count': len(patched) + len(already), 'newly_installed': len(patched),
            'module_names': sorted(patched + already)}
