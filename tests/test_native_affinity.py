"""Native caches must retain raw evidence without reviving rejected Dock scores."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from native_metrics import synchronize_affinity


class NativeAffinityTests(unittest.TestCase):
    def rows(self):
        key=dict(id='FuseDiff__A100_p034_r013',dataset='A100',model='FuseDiff',pair=34,
                 replicate=13,chemical_valid=True)
        native=dict(key,dual_Dock=True,MaxVina=27.608,raw_DHA=False)
        affinity=dict(key,scores=[27.608,-9.036],reference_scores=[-9.128,-7.794],
                      reference_complete=True,raw_dual_Dock=True,raw_MaxVina=27.608,
                      dual_Dock=False,MaxVina=None,DHA=False,score_upper_bound_kcal_mol=20.)
        return native,affinity

    def test_rejected_cached_score_keeps_raw_evidence_and_does_not_mutate_inputs(self):
        n,a=self.rows();before=copy.deepcopy(n)
        result=synchronize_affinity([n],[a])[0]
        self.assertFalse(result['dual_Dock'])
        self.assertIsNone(result['MaxVina'])
        self.assertTrue(result['raw_dual_Dock'])
        self.assertEqual(result['raw_MaxVina'],27.608)
        self.assertEqual(result['score_upper_bound_kcal_mol'],20.)
        self.assertEqual(n,before)
        self.assertEqual(synchronize_affinity([result],[a]),[result])

    def test_affinity_input_is_required(self):
        n,_=self.rows()
        with self.assertRaisesRegex(ValueError,'Explicit current affinity'):
            synchronize_affinity([n],None)

    def test_missing_duplicate_and_wrong_population_joins_are_rejected(self):
        n,a=self.rows()
        cases=[([], 'missing'),([a,a],'Duplicate affinity'),
               ([dict(a,pair=35)],'populations differ'),
               ([dict(a,chemical_valid=False)],'populations differ')]
        for rows,message in cases:
            with self.subTest(message=message),self.assertRaisesRegex(ValueError,message):
                synchronize_affinity([n],rows)
        with self.assertRaisesRegex(ValueError,'Duplicate native'):
            synchronize_affinity([n,n],[a])

    def test_affinity_using_old_score_domain_is_rejected(self):
        n,a=self.rows();a.update(dual_Dock=True,MaxVina=27.608)
        with self.assertRaisesRegex(ValueError,'current Dock acceptance rule'):
            synchronize_affinity([n],[a])

    def test_released_native_rows_match_current_affinity_by_attempt(self):
        native=json.loads((ROOT/'results/current/native/NATIVE_ROWS.json').read_text('utf-8'))
        affinity=json.loads((ROOT/'results/current/affinity/attempts.json').read_text('utf-8'))
        lookup={r['id']:r for r in affinity}
        self.assertEqual(len(lookup),len(affinity))
        self.assertEqual(len(native),len({r['id'] for r in native}))
        for n in native:
            a=lookup[n['id']]
            for key in ('dataset','model','pair','replicate','chemical_valid','dual_Dock',
                        'MaxVina','raw_dual_Dock','raw_MaxVina','score_upper_bound_kcal_mol'):
                self.assertEqual(n[key],a[key],(n['id'],key))
            self.assertEqual(n['raw_DHA'],a['DHA'],n['id'])


if __name__=='__main__':unittest.main()
