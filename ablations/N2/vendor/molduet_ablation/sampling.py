"""Frozen 100+1 sampler with common pair/replicate/step random streams."""
from dualflow.sample import sample as native_sample, draw_prior
from .rng import seed_for, isolated
from . import VERSION
from .behavior import ablation_behavior

def sample_request(model,pockets,sizes,condition_id,replicate,*,seed=202609260,
                   direction=None,already_canonical=False,steps=100,engineering=False):
    if steps!=100 and not engineering:
        raise ValueError('Formal generation requires 100 updates')
    single=model.variant=='ST'
    if single and (direction not in (0,1) or len(pockets)!=1):
        raise ValueError('ST needs exactly its requested single pocket')
    if not single and len(pockets)!=2:
        raise ValueError('Joint variant needs two pockets')
    device=pockets[0]['coords'].device
    import random,numpy as np,torch
    from .training import cpu_tree
    def capture_prior_rng():
        return dict(python=random.getstate(),numpy=np.random.get_state(),
                    torch_cpu=torch.get_rng_state().clone(),
                    torch_cuda=torch.cuda.get_rng_state(device).clone() if device.type=='cuda' else None)
    prior_seed=seed_for(seed,'prior',condition_id,replicate)
    with isolated(prior_seed,device):
        prior_rng_before=capture_prior_rng()
        both=draw_prior(sizes,2,device)
        prior_rng_after=capture_prior_rng()
    prior=[both[direction]] if single else both
    integ=model.native.integrator
    original=integ.step
    index=0
    def step(*args,**kwargs):
        nonlocal index
        with isolated(seed_for(seed,'sample_step',condition_id,replicate,index),device):
            result=original(*args,**kwargs)
        index+=1
        return result
    integ.step=step
    try:
        result=native_sample(model,pockets,sizes,steps=steps,prior=prior,
                             already_canonical=already_canonical,trace=True)
    finally:
        integ.step=original
    if index!=steps:
        raise RuntimeError('Wrong integration count')
    result.update(ablation_version=VERSION,variant=model.variant,condition_id=condition_id,
                  replicate=replicate,eval_seed=seed,direction=direction,engineering=engineering,
                  ablation_behavior=ablation_behavior(model.variant))
    result.update(initial_joint_prior=cpu_tree(both),prior_rng_before=prior_rng_before,
                  prior_rng_after=prior_rng_after,
                  seed_receipt=dict(common_eval_seed=seed,prior_seed=prior_seed,
                    integration_seeds=[seed_for(seed,'sample_step',condition_id,replicate,i) for i in range(steps)],
                    condition_id=condition_id,replicate=replicate,direction=direction,
                    scheme='numpy.SeedSequence named streams; no variant or training seed in sampling streams'))
    return result
