"""Shared CE once, mean two-pocket geometry, and optional local chemical CE."""
from training_objective import EXPECTED_TERMS, make_native_loss_computer


class JointObjective:
    def __init__(self, native_class, auxiliary_weight=.1):
        self.native = make_native_loss_computer(native_class)
        self.auxiliary_weight = auxiliary_weight

    def __call__(self, prediction, batch):
        import torch
        for key in ('mask', 'atomics', 'charges', 'bonds'):
            if not torch.equal(batch['data'][0][key], batch['data'][1][key]):
                raise ValueError('Shared chemical supervision requires matching target ' + key)
        branch_terms = []
        for i in range(2):
            branch_terms.append(self.native.compute_losses(
                batch['data'][i], batch['interpolated'][i],
                dict(prediction.shared, coords=prediction.coordinates[i]),
                prior=batch['prior'][i], times=batch['times'],
                pocket_data=batch['pockets'][i], inpaint_mode=False, inpaint_mask=None))
        # The two chemical inputs are the very same logits and target. Averaging
        # scalar losses retains exactly ONE chemical objective, without pooling
        # probabilities. Geometry retains its own target/pocket on each side.
        terms = {k: .5 * (branch_terms[0][k] + branch_terms[1][k]) for k in sorted(EXPECTED_TERMS)}
        if self.auxiliary_weight:
            for key, method in (('type', 'compute_type_loss'), ('charge', 'compute_charge_loss'), ('bond', 'compute_bond_loss')):
                values = [getattr(self.native, method)(batch['data'][i], prediction.auxiliary[i],
                          batch['data'][i]['mask']) for i in range(2)]
                terms['aux-' + key + '-loss'] = self.auxiliary_weight * .5 * sum(values)
        return dict(loss=sum(terms.values()), terms=terms)
