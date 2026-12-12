import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from rdkit import Chem

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('raw_outputs',ROOT/'evaluation/raw_outputs.py')
raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw)


class AssessmentRegression(unittest.TestCase):
    def test_unspecified_stereo_without_conformer_is_valid(self):
        m=Chem.MolFromSmiles('FC(Cl)Br');before=m.ToBinary()
        result=raw.assess_molecule(m)
        self.assertTrue(result['valid'])
        self.assertFalse(result['stereo_diagnostics']['recorded_supported_units_complete'])
        self.assertEqual(result['stereo_diagnostics']['from3d_status'],'unavailable_no_conformer')
        self.assertEqual(m.ToBinary(),before)

    def test_diagnostic_value_error_does_not_reject_chemistry(self):
        m=Chem.MolFromSmiles('FC(Cl)Br')
        with patch.object(raw,'_stereo_diagnostics',side_effect=ValueError('diagnostic unavailable')):
            result=raw.assess_molecule(m)
        self.assertTrue(result['valid']);self.assertEqual(result['stereo_diagnostics']['status'],'error')

    def test_bad_chemistry_stays_invalid(self):
        m=Chem.MolFromSmiles('CN(C)(C)C',sanitize=False)
        result=raw.assess_molecule(m)
        self.assertFalse(result['valid']);self.assertEqual(result['stage'],'chemical_sanitization')
        self.assertFalse(raw.assess_molecule(Chem.MolFromSmiles('CC.O'))['valid'])
        self.assertFalse(raw.assess_molecule(Chem.Mol())['valid'])

    def test_runtime_errors_propagate(self):
        m=Chem.MolFromSmiles('CC')
        for error in [RuntimeError('runtime failure'),MemoryError('allocation'),ImportError('missing runtime')]:
            with patch.object(Chem,'SanitizeMol',side_effect=error):
                with self.assertRaises(type(error)):raw.assess_molecule(m)
            with patch.object(raw,'_stereo_diagnostics',side_effect=error):
                with self.assertRaises(type(error)):raw.assess_molecule(m)

    def test_v3_repairs_only_official_single_N4_case(self):
        nitrogen=Chem.MolFromSmiles('CN(C)(C)C',sanitize=False)
        self.assertTrue(raw._sanitize_dualdiff_v3(nitrogen))
        self.assertEqual(Chem.MolToSmiles(nitrogen),'C[N+](C)(C)C')
        self.assertFalse(raw._sanitize_dualdiff_v3(Chem.MolFromSmiles('CC')))
        carbon=Chem.MolFromSmiles('CC(C)(C)(C)C',sanitize=False)
        with self.assertRaises(Chem.rdchem.AtomValenceException):raw._sanitize_dualdiff_v3(carbon)

    def test_explicit_v3_preserves_input_arrays(self):
        r={'pos':np.zeros((1,5,3)), 'v':np.array([[1,3,1,1,1]])}
        before={k:v.copy() for k,v in r.items()}
        molecule=Chem.MolFromSmiles('CN(C)(C)C',sanitize=False)
        molecule.AddConformer(Chem.Conformer(5))
        class Decoder:
            def reconstruct_from_generated(self,*args):return Chem.Mol(molecule)
        with patch.object(raw,'require_dualdiff_v3_environment'),patch.object(raw,'_reconstruction',return_value=Decoder()):
            mols,meta=raw.decode_dualdiff_v3(r,batch_index=0,transform_A_to_B=np.eye(4))
        self.assertEqual(len(mols),2);self.assertTrue(meta['official_N4_charge_repair'])
        self.assertEqual(meta['decoder_policy'],raw.DUALDIFF_V3_POLICY)
        for k in r:np.testing.assert_array_equal(r[k],before[k])


if __name__=='__main__':unittest.main()
