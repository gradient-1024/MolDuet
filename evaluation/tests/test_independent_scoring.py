"""Raw/local scoring failures must not prevent independent final Dock."""
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
import numpy as np
from evaluation import score_pose

class FakeVina:
    dock_calls=0
    def __init__(self,**kwargs):pass
    def set_receptor(self,*args):pass
    def compute_vina_maps(self,**kwargs):pass
    def set_ligand_from_string(self,*args):pass
    def score(self):raise ValueError('raw input outside grid')
    def dock(self,**kwargs):
        assert kwargs==dict(exhaustiveness=8,n_poses=9)
        type(self).dock_calls+=1
    def energies(self,**kwargs):return np.asarray([[-8.5]])
    def poses(self,**kwargs):return 'MOCK POSE'

class IndependentScoringTests(unittest.TestCase):
    def test_dock_runs_after_raw_and_local_failures(self):
        FakeVina.dock_calls=0
        with tempfile.TemporaryDirectory() as tmp,patch.object(score_pose,'Vina',FakeVina):
            result=score_pose.score_modes('',Path('receptor'),[0,0,0],Path(tmp),12)
        self.assertIsNone(result['raw']);self.assertIsNone(result['local'])
        self.assertEqual(result['Dock'],-8.5);self.assertEqual(FakeVina.dock_calls,1)

if __name__=='__main__':unittest.main()
