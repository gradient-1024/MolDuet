"""Missing observations remain undefined, not fabricated zero scores."""
import unittest,sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'analysis'))
from revised_metrics import compute

def grid(model='DualDiff',valid=True,scored=False):
    return [dict(dataset='R10',model=model,pair=p,replicate=k,chemical_valid=valid,
                 dual_Dock=scored,DHA=False,MaxVina=-7. if scored else None,
                 evaluation_population='all_scheduled_generation_attempts')
            for p in range(10) for k in range(32)]

class AffinityBoundaryTests(unittest.TestCase):
    def test_all_failed_docking(self):
        table,pairs,ci=compute(grid(),draws=127)
        self.assertIsNone(table[0]['MaxVina_pair_macro'])
        self.assertEqual(table[0]['DHA_valid_percent'],0.)
        for metric in ['MaxVina_mean','MaxVina_pair_macro']:
            stat=ci['statistics']['R10']['DualDiff'][metric]
            self.assertIsNone(stat['estimate']);self.assertIsNone(stat['CI95'])
            self.assertEqual(stat['finite_draws'],0)

    def test_no_valid_molecule(self):
        table,pairs,ci=compute(grid(valid=False),draws=127)
        self.assertIsNone(table[0]['DHA_valid_percent'])
        self.assertIsNone(ci['statistics']['R10']['DualDiff']['DHA_valid_percent']['CI95'])
        self.assertEqual(table[0]['DHA_all_percent'],0.)

    def test_missing_comparator_group(self):
        table,pairs,ci=compute(grid(scored=True),draws=127)
        self.assertEqual(table[0]['MaxVina_mean'],-7.)
        self.assertEqual(ci['Full_minus']['R10'],{})

    def test_zero_shared_successful_pairs(self):
        table,pairs,ci=compute(grid('Full')+grid(scored=True),draws=127)
        self.assertNotIn('MaxVina_mean',ci['Full_minus']['R10']['DualDiff'])
        self.assertNotIn('MaxVina_common_pair_difference',ci['Full_minus']['R10']['DualDiff'])
        self.assertIn('DHA_all_percent',ci['Full_minus']['R10']['DualDiff'])

if __name__=='__main__':unittest.main()
