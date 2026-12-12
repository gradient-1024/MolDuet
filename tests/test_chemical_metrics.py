"""Small independent semantic checks for the revised chemical metrics."""
import unittest
import sys
from pathlib import Path
from rdkit import Chem, DataStructs
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chemical_metrics as metrics


class ChemicalMetricSemantics(unittest.TestCase):
    def test_constitution_preserves_charge_and_isotope(self):
        keys=[metrics.connectivity(Chem.MolFromSmiles(s)) for s in ['CN','C[NH3+]','[13CH3]N']]
        self.assertEqual(len(set(keys)),3)

    def test_partial_identity_is_not_complete_isomer(self):
        mols=[Chem.MolFromSmiles(s) for s in ['FC(Cl)Br','F[C@H](Cl)Br','F[C@@H](Cl)Br']]
        self.assertEqual(len({metrics.connectivity(m) for m in mols}),1)
        states=[metrics.stereo(m) for m in mols]
        self.assertEqual([s['rdkit_supported_units_complete'] for s in states],[False,True,True])
        self.assertEqual(len({s['identity'] for s in states}),3)

    def test_diversity_weighting_and_diagonal(self):
        fps={k:metrics.FPGEN.GetFingerprint(Chem.MolFromSmiles(k)) for k in ['CCO','c1ccccc1']}
        sim=DataStructs.TanimotoSimilarity(fps['CCO'],fps['c1ccccc1'])
        distinct=metrics.diversity(['CCO','c1ccccc1'],fps)
        self.assertAlmostEqual(distinct['offdiagonal'],1-sim)
        self.assertAlmostEqual(distinct['including_diagonal_N2'],(1-sim)/2)
        duplicated=metrics.diversity(['CCO','CCO','c1ccccc1'],fps)
        self.assertAlmostEqual(duplicated['including_diagonal_N2'],4*(1-sim)/9)
        singleton=metrics.diversity(['CCO'],fps)
        self.assertIsNone(singleton['offdiagonal'])
        self.assertEqual(singleton['including_diagonal_N2'],0)

    def test_unspecified_stereo_enters_main_pool(self):
        m=Chem.MolFromSmiles('FC(Cl)Br');key=metrics.connectivity(m)
        props={k:1. for k in metrics.PROPERTIES}
        row=dict(id='test',chemical_valid=True,connectivity=key,scaffold='[ACYCLIC]',
                 recorded=metrics.stereo(m),stereo_analysis=metrics.stereo(m),properties=props,
                 properties_fresh_3D=props)
        summary=metrics.pool_summary([row],{key:metrics.FPGEN.GetFingerprint(m)},set(),set(),{key:0.})
        self.assertEqual(summary['chemical_valid'],1)
        self.assertEqual(summary['unique_connectivity'],1)
        self.assertEqual(summary['supported_RDKit_units_complete_attempts'],0)
        self.assertEqual(summary['properties_attempt_weighted']['QED']['n'],1)


if __name__=='__main__': unittest.main()
