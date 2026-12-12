"""Restrict actual atom/charge states to their trained, non-PAD support.

The original full-vocabulary prediction heads, CE and soft self-conditioning
remain intact. Only actual CTMC states and final discrete decoding use the
conditional valid-support distribution. Bond class zero remains NO_BOND.
This is a versioned sampling change, not a valence-repair operation.
"""
from types import MethodType
import torch
import torch.nn.functional as F


SUPPORT_VERSION = 'nonpad_state_support_v1'
VOCABULARIES = {'atomics': 15, 'charges': 8, 'bonds': 5}


def conditional_nonpad(probabilities):
    if probabilities.shape[-1] not in (15, 8):
        raise ValueError('Only the audited atom/charge vocabularies have PAD=0')
    real = probabilities[..., 1:]
    mass = real.sum(-1, keepdim=True)
    ok = (torch.isfinite(probabilities).all() & (probabilities >= 0).all()
          & (mass > 0).all())
    if probabilities.is_cuda:
        torch._assert_async(ok, 'Nonfinite or empty non-PAD predicted support')
    elif not bool(ok):
        raise ValueError('Nonfinite or empty non-PAD predicted support')
    return real / mass


def decoding_probabilities(probabilities):
    result = {}
    for key, n in VOCABULARIES.items():
        p = probabilities[key]
        if p.shape[-1] != n:
            raise ValueError(f'Unexpected {key} vocabulary')
        result[key] = (p if key == 'bonds' else F.pad(conditional_nonpad(p), (1, 0)))
    return result


def supported_uniform_sample_step(self, current, predicted, t, step_size, symmetrize=False):
    # This instance belongs to the audited de-novo 15/8/5 model only. Invoke the
    # unmodified class method at K=14/7, including its K-dependent Euler guard.
    original = type(self)._uniform_sample_step
    n = predicted.shape[-1]
    if n == 5:
        return original(self, current, predicted, t, step_size, symmetrize=symmetrize)
    if n not in (15, 8) or symmetrize:
        raise ValueError('Unsupported categorical modality for non-PAD state policy')
    # Zero vectors are padded tensor positions. Real one-hot PAD is forbidden;
    # the sampling entry also checks real-node masks before every integration.
    ok = (current[..., 0] == 0).all()
    if current.is_cuda:
        torch._assert_async(ok, 'PAD current state cannot enter the non-PAD flow')
    elif not bool(ok):
        raise ValueError('PAD current state cannot enter the non-PAD flow')
    sampled = original(self, current[..., 1:], conditional_nonpad(predicted),
                       t, step_size, symmetrize=False)
    return F.pad(sampled, (1, 0))


def install_categorical_support(integrator):
    if integrator.type_strategy != 'uniform-sample' or integrator.bond_strategy != 'uniform-sample':
        raise ValueError('Support wrapper requires the audited uniform categorical integrator')
    old = getattr(integrator, '_dualflow_support_version', None)
    if old not in (None, SUPPORT_VERSION):
        raise ValueError('Different categorical support policy already installed')
    integrator._uniform_sample_step = MethodType(supported_uniform_sample_step, integrator)
    integrator.step = MethodType(supported_step, integrator)
    integrator._dualflow_support_version = SUPPORT_VERSION
    return {'version': SUPPORT_VERSION, 'atom_states': 14, 'charge_states': 7,
            'bond_states': 5, 'full_prediction_vocabularies': [15, 8, 5],
            'loss_changed': False, 'soft_self_condition_changed': False,
            'bond_no_bond_preserved': True, 'upstream_source_modified': False}


def supported_step(self, current, predicted, prior, times, step_size):
    """Validate real categorical states and keep padded nodes/edges all zero."""
    if any(key in predicted for key in ('hybridization', 'interactions')):
        raise ValueError('This support policy is limited to atom/charge/bond de-novo generation')
    if current['mask'].shape != prior['mask'].shape:
        raise ValueError('Current and prior masks differ in shape')
    mask_ok = ((current['mask'] == prior['mask']).all()
               & ((prior['mask'] == 0) | (prior['mask'] == 1)).all()
               & (prior['mask'].sum(-1) > 0).all())
    if prior['mask'].is_cuda:
        torch._assert_async(mask_ok, 'Current/prior masks must agree and be binary nonempty')
    elif not bool(mask_ok):
        raise ValueError('Current/prior masks must agree and be binary nonempty')
    mask = prior['mask'].bool()
    for key in ('atomics', 'charges'):
        if current[key].shape[-1] != VOCABULARIES[key] or predicted[key].shape != current[key].shape:
            raise ValueError(f'Unexpected current/predicted {key} shape')
        real = current[key][mask]
        ok = ((real.argmax(-1) != 0).all() & torch.isfinite(real).all()
              & ((real == 0) | (real == 1)).all() & (real.sum(-1) == 1).all())
        if real.is_cuda:
            torch._assert_async(ok, 'Real atom/charge state is PAD or empty')
        elif not bool(ok):
            raise ValueError('Real atom/charge state is PAD or empty')
    updated = type(self).step(self, current, predicted, prior, times, step_size)
    for key in ('atomics', 'charges'):
        updated[key] = torch.where(mask[..., None], updated[key], 0.)
    pair = mask[:, :, None] & mask[:, None, :]
    updated['bonds'] = torch.where(pair[..., None], updated['bonds'], 0.)
    return updated
