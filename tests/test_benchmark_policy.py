"""Denominators follow full scheduled grids, including failed observations."""
from copy import deepcopy
import unittest
from analysis.benchmark_policy import load_policy, validate_policy, validate_attempt_grid
from analysis.revised_metrics import compute


def cohort():
    return [dict(dataset='R10', model='DualDiff', pair=p, replicate=k,
                 chemical_valid=k < 20, dual_Dock=k < 10, DHA=k < 5,
                 MaxVina=-8. if k < 10 else None,
                 evaluation_population='all_scheduled_generation_attempts')
            for p in range(10) for k in range(32)]


class BenchmarkPolicyTests(unittest.TestCase):
    def test_all_attempt_and_valid_denominators_keep_failures(self):
        table, _, boot = compute(cohort(), draws=32)
        self.assertEqual(table[0]['DHA_all_percent'], 100 * 50 / 320)
        self.assertEqual(table[0]['DHA_valid_percent'], 100 * 50 / 200)
        stats = boot['statistics']['R10']['DualDiff']
        self.assertEqual(stats['DHA_all_percent']['denominator'], 320)
        self.assertEqual(stats['DHA_valid_percent']['denominator'], 200)

    def test_reference_subset_cannot_replace_attempt_denominator(self):
        policy = deepcopy(load_policy())
        policy['A100']['Attempt_DHA_denominator'] = 1760
        with self.assertRaisesRegex(ValueError, 'every scheduled attempt'):
            validate_policy(policy)

    def test_asset_release_must_match_policy(self):
        with self.assertRaisesRegex(ValueError, 'Release differ'):
            validate_policy(load_policy(), 'different-release')

    def test_missing_and_duplicate_slots_are_rejected(self):
        rows = cohort()
        for changed in (rows[:-1], rows[:-1] + [rows[0]]):
            with self.assertRaisesRegex(ValueError, 'attempt grid'):
                validate_attempt_grid(changed)

    def test_auxiliary_method_has_only_r10_final_slots(self):
        rows = [dict(r, model='Graph-GA', evaluation_population='selected_after_search') for r in cohort()]
        validate_attempt_grid(rows)
        with self.assertRaisesRegex(ValueError, 'Unexpected method/panel'):
            validate_attempt_grid([dict(r, dataset='A100') for r in rows])
        with self.assertRaisesRegex(ValueError, 'Incorrect evaluation population'):
            validate_attempt_grid([dict(r, evaluation_population='all_scheduled_generation_attempts') for r in rows])


if __name__ == '__main__':
    unittest.main()
