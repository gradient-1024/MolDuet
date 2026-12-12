"""Invariant/scientific boundary controls, using original synthetic coordinates."""
import sys,pathlib,unittest,numpy as np
from rdkit import Chem
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'analysis'))
from native_torsion import evaluate_torsion_change,complete_stereo_maps,dihedral_degrees

def mol(smiles,xyz):
    m=Chem.MolFromSmiles(smiles);c=Chem.Conformer(m.GetNumAtoms());c.Set3D(True)
    for i,p in enumerate(xyz):c.SetAtomPosition(i,p)
    m.AddConformer(c);return m
class TorsionProtocol(unittest.TestCase):
    def test_no_rotatable_bond_is_not_zero(self):
        a=mol('CC',[[0,0,0],[1.5,0,0]]);r=evaluate_torsion_change(a,a)
        self.assertIsNone(r['torsion_max']);self.assertTrue(r['no_torsion']);self.assertFalse(r['unavailable'])
    def test_degenerate_torsion_unknown(self):
        a=mol('CCCC',[[0,0,0],[1.5,0,0],[3,0,0],[4.5,0,0]])
        r=evaluate_torsion_change(a,a);self.assertTrue(r['unavailable']);self.assertIsNone(r['torsion_max'])
    def test_graph_size_and_disconnected_rejected(self):
        a=mol('CC',[[0,0,0],[1.5,0,0]]);b=mol('CC.[He]',[[0,0,0],[1.5,0,0],[9,9,9]])
        with self.assertRaises(ValueError):complete_stereo_maps(a,b)
    def test_zero_for_identical_non_degenerate_conformation(self):
        a=mol('CCCC',[[0,1,0],[0,0,0],[1,0,0],[1,0,1]])
        r=evaluate_torsion_change(a,a);self.assertAlmostEqual(r['torsion_max'],0.)
        self.assertGreater(r['RMSD_cooptimal_maps'],1)
        b=Chem.RenumberAtoms(a,[3,1,0,2]);rr=evaluate_torsion_change(a,b)
        self.assertAlmostEqual(rr['torsion_max'],r['torsion_max'])
        self.assertEqual(rr['RMSD_cooptimal_maps'],r['RMSD_cooptimal_maps'])
    def test_endpoint_angle_wrap(self):
        x=np.array([[0,1,0],[0,0,0],[1,0,0],[1,np.cos(np.deg2rad(179)),np.sin(np.deg2rad(179))]])
        y=x.copy();y[-1,-1]*=-1
        da,db=dihedral_degrees(x,(0,1,2,3)),dihedral_degrees(y,(0,1,2,3))
        self.assertAlmostEqual(abs((da-db+180)%360-180),2.)
    def test_stereo_incompatible_graph_rejected(self):
        a=Chem.MolFromSmiles('F[C@](Cl)(Br)I');b=Chem.MolFromSmiles('F[C@@](Cl)(Br)I')
        with self.assertRaises(ValueError):complete_stereo_maps(a,b)
    def test_pyrazole_proton_is_not_exchangeable(self):
        a=Chem.MolFromSmiles('Cc1cn[nH]c1');raw=a.GetSubstructMatches(a,uniquify=False,useChirality=True)
        strict=complete_stereo_maps(a,a)
        self.assertGreater(len(raw),len(strict))
        self.assertTrue(all(a.GetAtomWithIdx(i).GetTotalNumHs()==a.GetAtomWithIdx(j).GetTotalNumHs() for mp in strict for i,j in enumerate(mp)))
if __name__=='__main__':unittest.main()
