"""Versioned architecture and training configuration, separate from v1 runs."""
from copy import deepcopy
from . import VERSION


def default_config():
    return dict(version=VERSION, run_id='molduet_v2_development',
        architecture=dict(node_dim=128, edge_dim=64, fusion_layers=[2, 5, 8], auxiliary_weight=.1, variant='Full'),
        stages=[dict(index=0, max_steps=12000, warmup_steps=500, seed=26101, trainable='adapter',
                     adapter_lr=1e-4, backbone_lr=5e-6, ema_decay=.999),
                dict(index=1, max_steps=18000, warmup_steps=500, seed=27101, trainable='tail',
                     adapter_lr=5e-5, backbone_lr=5e-6, ema_decay=.999)],
        rho=.95, global_pair_batch=16, precision='float32', tf32=False, clip_grad=10.,
        validate_every=500, checkpoint_every=1000, monitor_every=1000, monitoring_conditions=4,
        steps=100, common_eval_seed=202609260, checkpoint_selection='final_stage1_ema')


def validate_config(config):
    c = deepcopy(config)
    if c['version'] != VERSION:
        raise ValueError('Use the isolated v2 ablation configuration/version')
    from .representation import VARIANTS
    a = c['architecture']
    if a.get('variant') not in VARIANTS or a['node_dim'] != 128 or a['edge_dim'] != 64 or a['fusion_layers'] != [2, 5, 8] or a['auxiliary_weight'] != .1:
        raise ValueError('Only registered control variants and the approved B7 dual-zero intervention are allowed')
    if c['rho'] != .95 or c['precision'] != 'float32' or c['tf32']:
        raise ValueError('v2.0 retains the audited rho=.95 / FP32 / TF32-off recipe')
    if c['steps'] != 100 or c['global_pair_batch'] < 1 or c['clip_grad'] <= 0:
        raise ValueError('Invalid sampler or training budget')
    if c['architecture']['node_dim'] < 1 or c['architecture']['edge_dim'] < 1 or c['architecture']['auxiliary_weight'] < 0:
        raise ValueError('Invalid representation dimensions or auxiliary weight')
    for key in ('validate_every', 'checkpoint_every', 'monitor_every', 'monitoring_conditions'):
        if c[key] < 1:
            raise ValueError(key + ' must be positive')
    if len(c['stages']) != 2:
        raise ValueError('Specify adapter and tail stages')
    for i, s in enumerate(c['stages']):
        if s['index'] != i or s['trainable'] != ('adapter', 'tail')[i] or s['max_steps'] < 1:
            raise ValueError('Invalid training stage')
        if not 0 <= s['warmup_steps'] < s['max_steps'] or not 0 < s['ema_decay'] < 1:
            raise ValueError('Invalid warmup or EMA')
    return c
