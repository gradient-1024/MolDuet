"""Explicit continuation of the original warmup/cosine schedule, without restart."""
import numpy as np


def learning_rate_factor(step, config):
    extension = config.get('lr_extension')
    if extension and step >= extension['start_step']:
        progress = min(1., max(0., (step-extension['start_step']) /
                                   (extension['end_step']-extension['start_step'])))
        return extension['end_factor'] + (extension['start_factor']-extension['end_factor']) * .5 * (1+np.cos(np.pi*progress))
    warmup = config['warmup_steps']
    total = extension['original_max_steps'] if extension else config['max_steps']
    if warmup and step < warmup:
        return .1 + .9 * step / warmup
    progress = min(1., max(0., (step-warmup)/max(1, total-warmup)))
    return .1 + .9 * .5 * (1+np.cos(np.pi*progress))
