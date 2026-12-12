"""Shared EMA and optimizer helpers used by the published model trainers."""
from contextlib import contextmanager
import torch


class EMA:
    def __init__(self, model, decay=.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for key, value in model.state_dict().items():
            if value.is_floating_point():
                self.shadow[key].lerp_(value, 1 - self.decay)
            else:
                self.shadow[key].copy_(value)

    @contextmanager
    def applied(self, model):
        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        try:
            yield
        finally:
            model.load_state_dict(raw, strict=True)


def optimizer_for(model, config):
    adapters, backbone = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (adapters if name.startswith('adapters.') else backbone).append(parameter)
    groups = []
    if adapters:
        groups.append(dict(params=adapters, lr=config['adapter_lr'], name='adapter'))
    if backbone:
        groups.append(dict(params=backbone, lr=config['backbone_lr'], name='backbone'))
    optimizer = torch.optim.AdamW(groups, betas=(.9, .95), weight_decay=1e-12,
                                  amsgrad=True, foreach=True)
    # Transfer fine-tuning policy: declared update-wise warmup + cosine; all
    # conditional-flow/noise/loss settings remain the audited native recipe.
    from dualflow.lr_schedule import learning_rate_factor
    def factor(step):
        return learning_rate_factor(step, config)
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
