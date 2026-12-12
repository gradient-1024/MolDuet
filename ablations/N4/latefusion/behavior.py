from dualflow.behavior import behavior_record as base_behavior
from . import VERSION
def behavior_record():
    b=base_behavior();b.update(revision=VERSION,adapter='symmetric_end_fusion',chemical_readout='mean_absdiff_feature_MLP_shared_head',chemical_self_conditioning='shared_head_probabilities',memory_lifetime='no_shared_state_or_intermediate_exchange');return b
