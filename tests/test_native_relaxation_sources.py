"""Original-coordinate relaxation keeps excluded records and explicit source semantics."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'analysis'))
from current_inputs import compare
from native_metrics import strain_endpoints
from native_strain import calculate
from recompute_strain_original import plan_recalculation


class RelaxationSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        molecule = Chem.AddHs(Chem.MolFromSmiles('CCCO'))
        if AllChem.EmbedMolecule(molecule, randomSeed=71) != 0:
            raise RuntimeError('Could not construct test conformer')
        cls.raw = Chem.RemoveHs(molecule).ToBinary()
        result = calculate(('Full__R10_p000_r000', 0, cls.raw))
        cls.admitted = strain_endpoints([result])[0][0]
        if not cls.admitted['conditional_energy_proxy_admitted']:
            raise RuntimeError('Test conformer must satisfy endpoint admission')
        excluded = dict(result, id='Full__R10_p000_r001', source_identity_complete=False)
        cls.excluded = strain_endpoints([excluded])[0][0]

    def write_native(self, root):
        path = root/self.admitted['id']/'side_0.bin'
        path.parent.mkdir(parents=True)
        path.write_bytes(self.raw)

    def test_directory_and_zip_preserve_population_and_excluded_values(self):
        inputs = [self.excluded, self.admitted]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.write_native(root)
            bundle = root/'molecules.zip'
            with zipfile.ZipFile(bundle, 'w') as archive:
                archive.writestr('native/'+self.admitted['id']+'/side_0.bin', self.raw)
            plans = [plan_recalculation(inputs, source, 'preserve-excluded')
                     for source in (root, bundle)]
            self.assertEqual(plans[0], plans[1])
            tasks, retained, sources = plans[0]
            self.assertEqual(len(tasks), 1)
            self.assertEqual(retained, [self.excluded])
            self.assertEqual(sources['counts'], dict(original_coordinates=1, recorded_excluded_result=1))
            self.assertEqual([r['source_kind'] for r in sources['records']],
                             ['recorded_excluded_result', 'original_coordinates'])

    def test_missing_admitted_source_is_rejected_even_with_false_cached_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            forged = dict(self.admitted, conditional_energy_proxy_admitted=False)
            with self.assertRaisesRegex(ValueError, 'admitted conformers'):
                plan_recalculation([forged], tmp, 'preserve-excluded')

    def test_strict_policy_requires_excluded_source_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, 'original native conformers are absent'):
                plan_recalculation([self.excluded], tmp)

    def test_duplicate_sides_and_mismatched_identity_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'Duplicate native side'):
                plan_recalculation([self.admitted, self.admitted], tmp)
            with self.assertRaisesRegex(ValueError, 'metadata does not match'):
                plan_recalculation([dict(self.admitted, dataset='A100')], tmp)
            with self.assertRaisesRegex(ValueError, 'Expected a native attempt ID'):
                plan_recalculation([dict(self.admitted, id='../outside')], tmp)

    def test_cli_writes_scientific_results_and_per_side_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.write_native(root)
            inputs = [self.excluded, self.admitted]
            rows = root/'rows.json'; rows.write_text(json.dumps(inputs), encoding='utf-8')
            output = root/'results'
            result = subprocess.run([sys.executable, str(ROOT/'analysis/recompute_strain_original.py'),
                '--structures', str(root), '--strain-rows', str(rows), '--output', str(output),
                '--missing-structures', 'preserve-excluded', '--workers', '1'],
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            expected_rows, expected_summary = strain_endpoints(inputs)
            compare(json.loads((output/'STRAIN_ROWS.json').read_text()), expected_rows)
            compare(json.loads((output/'STRAIN_SUMMARY.json').read_text()), expected_summary)
            sources = json.loads((output/'RELAXATION_SOURCES.json').read_text())
            self.assertEqual([r['id'] for r in sources['records']], [r['id'] for r in inputs])
            self.assertEqual(sources['counts']['recorded_excluded_result'], 1)


if __name__ == '__main__':
    unittest.main()
