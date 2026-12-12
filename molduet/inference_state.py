"""Validate a final EMA without requiring optimizer or training RNG state."""


def require_final_ema(saved, config, *, version, behavior, loss_config, purpose):
    if saved.get('format') != version or saved.get('purpose') != purpose:
        raise ValueError('Checkpoint model family or purpose does not match')
    if (saved.get('config') != config or saved.get('behavior') != behavior
            or saved.get('loss_config') != loss_config):
        raise ValueError('Checkpoint configuration, behavior or objective does not match')
    if (saved.get('stage') != 1 or saved.get('complete') is not True
            or saved.get('next_step') != config['stages'][1]['max_steps']):
        raise ValueError('Sampling requires the complete final stage-2 EMA')
    if not isinstance(saved.get('ema'), dict) or not saved['ema']:
        raise ValueError('Checkpoint has no EMA model state')
    return saved['ema']
