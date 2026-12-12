from dualflow.behavior import behavior_record
from . import VERSION

def ablation_behavior(variant):
    single=variant=='ST'
    return dict(version=VERSION,variant=variant,base_recipe=behavior_record(),
                network_pockets=1 if single else 2,
                feature_communication=variant not in ('L','ST'),
                chemical_fusion='single_side' if single else 'arithmetic_probability_mean',
                training_alignment='independent_per_endpoint' if single else 'joint_common_Hungarian',
                raw_prior='rho=.95_two_draws_select_single_marginal' if single else 'rho=.95_joint',
                post_alignment_rho_guarantee=False,
                alignment_pairing='independent_permutations' if single else 'same_permutation',
                checkpoint_selection='final_EMA',generation_steps=100)
