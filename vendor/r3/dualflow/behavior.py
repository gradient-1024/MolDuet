"""Explicit behavioral provenance: tensor-key compatibility is not resume safety."""
from copy import deepcopy

BEHAVIOR = {
    'revision': 'dualflow_correlated_prior_20260919_v3',
    'coordinate_normalization': 'masked_coordnorm_v1',
    'prior': 'paired_rho0.95_real_n_zero_com_v1',
    'adapter': 2,
    'categorical_states': 'nonpad_state_support_v1',
    'prediction_and_loss_vocabularies': [15, 8, 5],
    'chemical_readout': 'arithmetic_probability_mean_v1',
    'coordinate_training_recipe': 'native_endpoint_denoising_sigma0.3_beta1.8_1',
    'pocket_frame': 'proper_geometric_anchors_v1',
}


def behavior_record():
    return deepcopy(BEHAVIOR)


def require_behavior(checkpoint):
    if checkpoint.get('behavior') != BEHAVIOR:
        raise ValueError('Checkpoint behavior differs or is missing. Legacy tensor keys are not '
                         'evidence of compatible normalization, prior, adapter or sampler. '
                         'Use the original runtime for legacy evaluation; silent resume/init is forbidden.')
