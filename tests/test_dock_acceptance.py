"""A score-domain failure changes scoring eligibility, not DHA populations."""
import unittest
from analysis.dock_acceptance import accepted_dual_score


class DockAcceptanceTests(unittest.TestCase):
    def test_inclusive_signed_domain(self):
        self.assertTrue(accepted_dual_score([-8.0,20.0]))
        self.assertTrue(accepted_dual_score([0.0,-5.0]))
        self.assertFalse(accepted_dual_score([-8.0,20.000001]))

    def test_both_sides_must_be_finite(self):
        for scores in ([None,-8],[-8,float('nan')],[-8,float('inf')],[-8],[-8,False]):
            self.assertFalse(accepted_dual_score(scores))

    def test_sensitivity_uses_the_same_rule(self):
        self.assertFalse(accepted_dual_score([-9.,15.],10.))
        self.assertTrue(accepted_dual_score([-9.,15.],20.))
        self.assertTrue(accepted_dual_score([-9.,45.],50.))

if __name__=='__main__':unittest.main()
