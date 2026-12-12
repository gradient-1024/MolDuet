"""Scientific controls for invariant distance, E/Z coverage and unknown evidence."""
import pathlib,sys,unittest,numpy as np
from rdkit import Chem
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'analysis'))
from native_geometry import evaluate_planarity,plane_evidence,three_valued_all
from native_stereo import classify_pair

def molecule(smiles,xyz):
 m=Chem.MolFromSmiles(smiles);c=Chem.Conformer(m.GetNumAtoms())
 for i,x in enumerate(xyz):c.SetAtomPosition(i,list(map(float,x)))
 m.AddConformer(c);return m

def fixture(trans=False,z=0.):
 return molecule('CC=CC',[[-.7,1.2,0.],[0.,0.,0.],[1.34,0.,0.],[2.04,-1.2 if trans else 1.2,z]])

class PlanarityControls(unittest.TestCase):
 def test_three_valued_conjunction(self):
  self.assertIs(three_valued_all([]),True)
  self.assertIs(three_valued_all([True,None]),None)
  self.assertIs(three_valued_all([None,False]),False)
 def test_implicit_h_alkene_is_actually_measured(self):
  e=evaluate_planarity(fixture());self.assertEqual(len(e['matched_double_groups']),0)
  self.assertEqual(len(e['ez_units']),1);self.assertIs(e['double_bond_flatness'],True)
  self.assertEqual(next(iter(e['ez_units'].values()))['atom_indices'],[0,1,2,3])
 def test_imine_is_included(self):
  e=evaluate_planarity(molecule('CC=NC',[[-.7,1.2,0.],[0,0,0],[1.3,0,0],[2,1.2,0]]))
  self.assertEqual(len(e['ez_units']),1);self.assertIs(e['double_bond_flatness'],True)
  self.assertEqual(next(iter(e['ez_units'].values()))['endpoint_elements'],['C','N'])
 def test_rigid_motion_reflection_and_renumbering_invariant(self):
  m=fixture(z=2.5);before=evaluate_planarity(m);v=next(iter(before['ez_units'].values()))['max_absolute_distance']
  rng=np.random.default_rng(20261029)
  for determinant in (1.,-1.):
   q,_=np.linalg.qr(rng.normal(size=(3,3)));q[:,0]*=np.linalg.det(q)*determinant
   mm=Chem.Mol(m)
   for i,x in enumerate(m.GetConformer().GetPositions()@q+np.array([12.,-8.,4.])):mm.GetConformer().SetAtomPosition(i,x.tolist())
   mm=Chem.RenumberAtoms(mm,[3,1,0,2]);e=evaluate_planarity(mm);w=next(iter(e['ez_units'].values()))['max_absolute_distance']
   self.assertAlmostEqual(v,w,places=12);self.assertEqual(before['double_bond_flatness'],e['double_bond_flatness'])
 def test_collinear_is_unknown_not_pass_or_fail(self):
  e=evaluate_planarity(molecule('CC=CC',[[0,0,0],[1,0,0],[2,0,0],[3,0,0]]))
  self.assertIs(e['double_bond_flatness'],None)
 def test_insufficient_points_are_unknown(self):
  self.assertIs(plane_evidence(np.eye(3),[0,1,2])['passed'],None)
 def test_isotropic_tetrahedron_has_no_unique_best_plane(self):
  e=plane_evidence(np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]),range(4))
  self.assertIs(e['passed'],None);self.assertIn('nonunique_best_fit_plane',e['reasons'])
 def test_local_conflict_survives_unrelated_global_false(self):
  r=classify_pair([fixture(),fixture(trans=True)],[{'geometry':{'double_bond_flatness':False}}]*2)
  self.assertTrue(all(v['state']=='D' for v in r['modes'].values()))
 def test_planarity_does_not_mutate_coordinates(self):
  m=fixture(z=2.5);x=m.GetConformer().GetPositions().copy();evaluate_planarity(m)
  self.assertTrue(np.array_equal(x,m.GetConformer().GetPositions()))

if __name__=='__main__':unittest.main()
