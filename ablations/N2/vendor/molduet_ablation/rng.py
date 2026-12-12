"""Stateless, named experimental streams; never Python's randomized hash()."""
from contextlib import contextmanager
import random
import numpy as np
import torch

STREAMS = {'data': 10, 'time': 20, 'prior': 30, 'interpolation': 40,
           'self_condition': 50, 'init': 60, 'sample_step': 70, 'embed': 80, 'forward':90, 'dock':100}

def seed_for(seed, stream, *coordinates):
    words = [int(seed), STREAMS[stream]]
    for value in coordinates:
        if isinstance(value, str):
            encoded = value.encode('utf-8')
            words.extend([len(encoded), *encoded])
        else:
            words.extend([1, int(value)])
    return int(np.random.SeedSequence(words).generate_state(1)[0])

@contextmanager
def isolated(seed, device=None):
    py, np_state = random.getstate(), np.random.get_state()
    devices = [] if device is None or torch.device(device).type == 'cpu' else [torch.device(device).index or 0]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(int(seed))
        for index in devices:
            with torch.cuda.device(index):
                torch.cuda.manual_seed(int(seed))
        random.seed(int(seed)); np.random.seed(int(seed) % 2**32)
        try:
            yield
        finally:
            random.setstate(py); np.random.set_state(np_state)

def initialize_named(model, seed):
    # Same-shaped, same-named matrices start identically across variants. Width
    # compensation legitimately changes tensors; output remains exactly zero.
    for name, module in model.adapters.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)):
            device=next(module.parameters()).device
            with isolated(seed_for(seed, 'init', name),device):
                module.reset_parameters()
    for adapter in model.adapters:
        torch.nn.init.zeros_(adapter.output.weight)
        if hasattr(adapter,'gate_logit'):torch.nn.init.zeros_(adapter.gate_logit)
