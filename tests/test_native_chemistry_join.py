"""Endpoint controls: inclusive screen, filter before dedup, and applicability."""
import pathlib,sys,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'analysis'))
from native_chemistry_join import MODES,qualified_chemistry,screened

def chemical(i,sa=6,model='Full'):
    return dict(id=f'{model}__R10_p000_r{i:03d}',model=model,dataset='R10',pair=0,replicate=i,
        chemical_valid=True,cohort='fixed_generation_attempts',connectivity='C',scaffold='[ACYCLIC]',
        properties=dict(MW=500,logP=5,rotatable_bonds=10,SA_raw=sa,QED=.5,TPSA=10))

def native(c):
    return {**{k:c[k] for k in ['id','model','dataset','pair','replicate','chemical_valid']},
        'identity_sides':['C','C'],'stereo_complete_sides':[True,True],
        'modes':{m:dict(native_qualified=True,JointHit=True) for m in MODES}}

class Endpoints(unittest.TestCase):
    def test_inclusive_limits(self):
        self.assertTrue(screened(chemical(0)))
        self.assertFalse(screened(chemical(0,6.00001)))
    def test_property_before_dedup(self):
        rows=[chemical(0,7),chemical(1,6)]
        _,q,_,_=qualified_chemistry([native(c) for c in rows],rows)
        for g in q:
            self.assertEqual(g['columns']['J']['representative_attempt_ids'],[rows[0]['id']])
            self.assertEqual(g['columns']['JP']['representative_attempt_ids'],[rows[1]['id']])
            self.assertEqual(g['columns']['JP']['panel_nonempty_ring_scaffold_count'],0)
    def test_non_native_is_not_a_zero_endpoint(self):
        p,q,flags,_=qualified_chemistry([],[chemical(0,model='DualDiff')])
        self.assertFalse(p[0]['native_qualification_applicable'])
        self.assertEqual(q,[])
        self.assertIsNone(flags[0]['modes'])
    def test_partial_identity_cannot_be_qualified(self):
        c=chemical(0);n=native(c);n['stereo_complete_sides']=[False,True]
        with self.assertRaises(AssertionError):qualified_chemistry([n],[c])

if __name__=='__main__':unittest.main()
