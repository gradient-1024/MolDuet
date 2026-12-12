"""Stage/checkpoint primitives shared by the CLI and real integration tests."""
from copy import deepcopy
import random
import numpy as np
import torch
from dualflow.train import EMA, optimizer_for
from dualflow.behavior import behavior_record
from training_objective import LOSS_CONFIG
from . import VERSION
from .behavior import ablation_behavior

def cpu_tree(value):
    """Own every tensor, including Adam's CPU step counters."""
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(cpu_tree(v) for v in value)
    return deepcopy(value)

def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'].cpu())
    if s['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])

def checkpoint(model,optimizer,scheduler,ema,config,stage,next_step,*,world=1,states=None,bindings=None):
    return dict(format=VERSION,config=deepcopy(config),stage=stage,next_step=next_step,
                complete=next_step==config['stages'][stage]['max_steps'],world=world,
                model=cpu_tree(model.state_dict()),ema=cpu_tree(ema.shadow),
                optimizer=cpu_tree(optimizer.state_dict()),scheduler=deepcopy(scheduler.state_dict()),
                rng=cpu_tree(states or [rng_state()]),loss_config=deepcopy(LOSS_CONFIG),behavior=behavior_record(),
                bindings=bindings or {},purpose='ablation_training',ablation_behavior=ablation_behavior(config['variant']))

def require_checkpoint(saved,config,stage,*,resume=False,world=1,engineering=False):
    if saved.get('purpose')!=('engineering_validation_only' if engineering else 'ablation_training'):
        raise ValueError('Engineering checkpoints cannot enter formal experiments')
    if saved.get('format')!=VERSION or saved.get('loss_config')!=LOSS_CONFIG or saved.get('behavior')!=behavior_record():
        raise ValueError('Checkpoint behavior mismatch')
    if saved.get('ablation_behavior')!=ablation_behavior(config['variant']):raise ValueError('Ablation behavior mismatch')
    if resume:
        if saved['config']!=config or saved['stage']!=stage or saved['world']!=world:
            raise ValueError('Resume contract mismatch')
        if not 0<=saved['next_step']<=config['stages'][stage]['max_steps']:
            raise ValueError('Invalid resume cursor')
    else:
        parent=saved['config']
        allowed=(parent==config or (config['variant']=='F' and config['strategy']=='T1' and
                 parent['variant']=='F' and parent['strategy']=='T0' and parent['seed_index']==config['seed_index']))
        if stage!=1 or not allowed or saved['stage']!=0 or not saved['complete'] or saved['next_step']!=12000:
            raise ValueError('Stage 1 must initialize from its own complete 12k EMA (T1 may reuse F/T0)')

def make_stage(model,config,stage,saved=None,*,resume=False,world=1,engineering=False):
    model.set_trainable(config['stages'][stage]['trainable'])
    if saved is None and stage!=0:
        raise ValueError('Missing stage-parent checkpoint')
    if saved is not None:
        require_checkpoint(saved,config,stage,resume=resume,world=world,engineering=engineering)
        model.load_state_dict(saved['model' if resume else 'ema'],strict=True)
    optimizer,scheduler=optimizer_for(model,config['stages'][stage])
    ema=EMA(model,.999);cursor=0
    if resume:
        optimizer.load_state_dict(deepcopy(saved['optimizer']));scheduler.load_state_dict(deepcopy(saved['scheduler']))
        device=next(model.parameters()).device
        ema.shadow={k:v.to(device).clone() for k,v in saved['ema'].items()};cursor=saved['next_step']
    return optimizer,scheduler,ema,cursor

def check_gradients(model):
    parameters=[p for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not parameters or not all(bool(torch.isfinite(p.grad).all()) for p in parameters):
        raise FloatingPointError('Missing or non-finite gradients')
    return torch.nn.utils.clip_grad_norm_(parameters,10.,error_if_nonfinite=True)
