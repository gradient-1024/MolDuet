"""Disjoint optimizer groups and v2-only exact-resume / EMA stage transitions."""
from copy import deepcopy
import random
import numpy as np
import torch
from dualflow.train import EMA
from dualflow.lr_schedule import learning_rate_factor
from training_objective import LOSS_CONFIG
from . import VERSION, CHECKPOINT_PURPOSE
from .behavior import behavior_record


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    return deepcopy(value)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def optimizer_for(model, stage):
    shared, backbone = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (backbone if name.startswith('native.') else shared).append(p)
    groups = [dict(params=shared, lr=stage['adapter_lr'], name='v2_shared_private')]
    if backbone:
        groups.append(dict(params=backbone, lr=stage['backbone_lr'], name='native_tail'))
    optimizer = torch.optim.AdamW(groups, betas=(.9, .95), weight_decay=1e-12, amsgrad=True, foreach=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_factor(step, stage))
    return optimizer, scheduler


def checkpoint(model, optimizer, scheduler, ema, config, stage, next_step, *, world=1, states=None, bindings=None):
    return dict(format=VERSION, config=deepcopy(config), stage=stage, next_step=next_step,
                complete=next_step == config['stages'][stage]['max_steps'], world=world,
                model=cpu_tree(model.state_dict()), ema=cpu_tree(ema.shadow),
                optimizer=cpu_tree(optimizer.state_dict()), scheduler=deepcopy(scheduler.state_dict()),
                rng=cpu_tree(states or [rng_state()]), loss_config=deepcopy(LOSS_CONFIG),
                bindings=bindings or {}, behavior=behavior_record(), purpose=CHECKPOINT_PURPOSE)


def require_checkpoint(saved, config, stage, *, resume=False, world=1, engineering=False):
    purpose = 'engineering_validation_only' if engineering else CHECKPOINT_PURPOSE
    if saved.get('format') != VERSION or saved.get('purpose') != purpose:
        raise ValueError('v1 and engineering checkpoints cannot enter formal v2 training')
    if saved['config'] != config or saved['loss_config'] != LOSS_CONFIG or saved.get('behavior') != behavior_record():
        raise ValueError('Architecture/training configuration changed')
    if resume:
        if saved['stage'] != stage or saved['world'] != world or len(saved['rng']) != world:
            raise ValueError('Exact resume requires the same stage and world size')
        if not 0 <= saved['next_step'] <= config['stages'][stage]['max_steps']:
            raise ValueError('Invalid resume cursor')
    elif not (stage == 1 and saved['stage'] == 0 and saved['complete'] and
              saved['next_step'] == config['stages'][0]['max_steps']):
        raise ValueError('Tail must initialize from its own complete adapter-stage EMA')


def make_stage(model, config, stage, saved=None, *, resume=False, world=1, engineering=False):
    model.set_trainable(config['stages'][stage]['trainable'])
    if stage and saved is None:
        raise ValueError('Tail stage requires a v2 adapter checkpoint')
    if saved is not None:
        require_checkpoint(saved, config, stage, resume=resume, world=world, engineering=engineering)
        model.load_state_dict(saved['model' if resume else 'ema'], strict=True)
    optimizer, scheduler = optimizer_for(model, config['stages'][stage])
    ema, start = EMA(model, config['stages'][stage]['ema_decay']), 0
    if resume:
        optimizer.load_state_dict(deepcopy(saved['optimizer']))
        scheduler.load_state_dict(deepcopy(saved['scheduler']))
        device = next(model.parameters()).device
        ema.shadow = {k: v.to(device).clone() for k, v in saved['ema'].items()}
        start = saved['next_step']
    return optimizer, scheduler, ema, start


def check_gradients(model, limit=10.):
    parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not parameters:
        raise RuntimeError('No trainable parameter received gradients')
    return torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=True)
