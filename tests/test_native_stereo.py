"""Scientific controls; does not depend on private audit files."""
import pathlib,sys,unittest
from unittest.mock import patch
import numpy as np
from rdkit import Chem
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'analysis'))
from native_stereo import classify_pair,all_maps
from native_cumulene import has_unsupported_cumulene

def tetrahedron():
    mol=Chem.MolFromSmiles('FC(Cl)(Br)I')
    xyz=np.array([[1.,1.,1.],[0.,0.,0.],[-1.,-1.,1.],[-1.,1.,-1.],[1.,-1.,-1.]])
    conf=Chem.Conformer(mol.GetNumAtoms())
    for i,x in enumerate(xyz):conf.SetAtomPosition(i,x.tolist())
    mol.AddConformer(conf)
    return mol

def transform(mol,matrix,offset):
    copy=Chem.Mol(mol);xyz=copy.GetConformer().GetPositions()@matrix+offset
    for i,x in enumerate(xyz):copy.GetConformer().SetAtomPosition(i,x.tolist())
    return copy

class NativeStereoControls(unittest.TestCase):
    def classify(self,a,b):
        return classify_pair([a,b],[{'geometry':{'double_bond_flatness':True}}]*2)

    def test_proper_rotation_and_translation_preserve_S(self):
        a=tetrahedron();b=transform(a,np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]]),np.array([12.,-4.,5.]))
        before=a.GetConformer().GetPositions().copy();r=self.classify(a,b)
        self.assertTrue(all(x['state']=='S' for x in r['modes'].values()))
        self.assertTrue(np.array_equal(before,a.GetConformer().GetPositions()))

    def test_reflection_gives_supported_conflict(self):
        a=tetrahedron();b=transform(a,np.diag([-1.,1.,1.]),np.zeros(3));r=self.classify(a,b)
        self.assertTrue(all(x['state']=='D' for x in r['modes'].values()))

    def test_flat_unspecified_is_unresolved_not_conflict(self):
        a=tetrahedron();b=Chem.Mol(a)
        for i,x in enumerate(b.GetConformer().GetPositions()):b.GetConformer().SetAtomPosition(i,[float(x[0]),float(x[1]),0.])
        r=self.classify(b,b)
        self.assertTrue(all(x['state']=='U' for x in r['modes'].values()))

    def test_atom_renumbering_preserves_S(self):
        a=tetrahedron();b=Chem.RenumberAtoms(a,[4,3,2,1,0]);r=self.classify(a,b)
        self.assertTrue(all(x['state']=='S' for x in r['modes'].values()))
        self.assertEqual((r['tetra_centers'],r['double_centers']),(1,0))
        reverse=self.classify(b,a)
        self.assertEqual((reverse['tetra_centers'],reverse['double_centers']),(1,0))

    def test_constitutional_graph_mismatch_is_not_stereo_conflict(self):
        for left,right in [('FC(Cl)(Br)I','F[C@](Cl)(Br)I.[He]'),('CC.[He]','CC.[He]'),('CC','CN'),('','')]:
            with self.subTest(left=left,right=right),self.assertRaises(ValueError):
                all_maps(Chem.MolFromSmiles(left),Chem.MolFromSmiles(right))

    def test_truncated_mapping_set_is_rejected(self):
        with patch('native_stereo.MAP_LIMIT',1),self.assertRaisesRegex(ValueError,'enumeration hit cap'):
            all_maps(Chem.MolFromSmiles('CC'),Chem.MolFromSmiles('CC'))

    def test_equivalent_cumulene_ends_not_misclassified(self):
        for smi in ['O=C=O','C=C=C','CC=C=C(C)C']:
            self.assertFalse(has_unsupported_cumulene(Chem.MolFromSmiles(smi)))
        self.assertTrue(has_unsupported_cumulene(Chem.MolFromSmiles('FC(Cl)=C=C(Br)I')))

if __name__=='__main__':unittest.main()
