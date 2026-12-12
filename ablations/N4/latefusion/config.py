from copy import deepcopy
from . import VERSION
def validate_config(config):
    c=deepcopy(config)
    assert c['version']==VERSION and c['architecture']['variant']=='LateFusion'
    assert c['rho']==.95 and c['precision']=='float32' and not c['tf32']
    assert c['steps']==100 and c['global_pair_batch']==16
    assert c['architecture']['auxiliary_weight']==.1
    assert [s['trainable'] for s in c['stages']]==['adapter','tail']
    return c
