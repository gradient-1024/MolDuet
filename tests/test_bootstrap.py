"""Scientific invariants for the whole-pair pooled estimator."""
import unittest
import numpy as np
from analysis.bootstrap import interval, pooled_bootstrap


class BootstrapTests(unittest.TestCase):
    def test_successful_mean_uses_pooled_counts_not_equal_pair_means(self):
        # The first pair has one successful score; the second has three.
        indices = np.array([[0, 1], [0, 0], [1, 1]])
        result, samples = pooled_bootstrap([-10, -6], [1, 3], indices)
        self.assertEqual(result["estimate"], -4)
        np.testing.assert_array_equal(samples, [-4, -10, -2])

    def test_failure_only_pair_is_retained_in_yield_denominator(self):
        indices = np.array([[0, 1], [0, 0], [1, 1]])
        result, samples = pooled_bootstrap([0, 2], [2, 2], indices)
        self.assertEqual(result["estimate"], .5)
        np.testing.assert_array_equal(samples, [.5, 0, 1])

    def test_empty_score_resample_is_undefined_not_zero(self):
        indices = np.array([[0, 0], [0, 1]])
        result, samples = pooled_bootstrap([0, -5], [0, 1], indices)
        self.assertTrue(np.isnan(samples[0]))
        self.assertEqual(result["finite_draws"], 1)
        self.assertEqual(result["CI95"], [-5, -5])
        self.assertIsNone(interval([np.nan]))


if __name__ == "__main__":
    unittest.main()
