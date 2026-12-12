"""Fixed-parameter energies must preserve input geometry and use current admission."""
import sys
from pathlib import Path
import unittest
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
from native_strain import calculate
from native_metrics import strain_endpoints

class NativeStrainTests(unittest.TestCase):
    def test_original_object_is_immutable_and_current_endpoint_is_applied(self):
        mol=Chem.AddHs(Chem.MolFromSmiles('CCCO'))
        self.assertEqual(AllChem.EmbedMolecule(mol,randomSeed=71),0)
        mol=Chem.RemoveHs(mol)
        raw=mol.ToBinary();xyz=mol.GetConformer().GetPositions().copy()
        row=calculate(('Full__R10_p000_r000',0,raw))
        self.assertTrue(row['available'],row)
        self.assertEqual(raw,mol.ToBinary())
        np.testing.assert_array_equal(xyz,mol.GetConformer().GetPositions())
        self.assertAlmostEqual(row['strain'],row['native_energy']-row['relaxed_energy'])
        result,_=strain_endpoints([row])
        self.assertEqual(result[0]['conditional_energy_proxy_admitted'],
                         row['hydrogen_converged'] and row['local_converged'] and row['nonnegative'])
        self.assertEqual(result[0]['stereo_evidence_state'],'complete_supported_label_match')
        row['admitted']=not result[0]['conditional_energy_proxy_admitted']
        current,_=strain_endpoints([row])
        self.assertNotIn('admitted',current[0])
        self.assertEqual(current[0]['conditional_energy_proxy_admitted'],
                         result[0]['conditional_energy_proxy_admitted'])

if __name__=='__main__':unittest.main()
