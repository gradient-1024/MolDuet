"""The v2 runtime contract, distinct from inherited v1 support utilities."""
from dualflow.behavior import behavior_record as base_behavior
from . import VERSION


def behavior_record():
    behavior = base_behavior()
    behavior.update(revision=VERSION, adapter='shared_private_node_edge_memory_v2',
                    chemical_readout='learned_shared_feature_head_v2',
                    chemical_self_conditioning='shared_head_probabilities',
                    memory_lifetime='within_one_forward_across_decoder_layers')
    return behavior
