"""Paper aliases preserve scientific identifiers and complete sampling requests."""
import json
from pathlib import Path
import tempfile
import unittest

from molduet.naming import METRIC_NAMES, ablation_directory, model_key, panel_key
from scripts.build_sampling_requests import build


class NomenclatureTests(unittest.TestCase):
    def test_sampling_aliases_preserve_full_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for internal in ('A100', 'R10'):
                target = root/'data'/internal
                target.mkdir(parents=True)
                (target/'input.pt').write_bytes(b'fixed conditioning tensor')
            (root/'data/A100/pairs.json').write_text(json.dumps([
                dict(pair_index=0, atom_count=34, endpoints=['DDF_E0154', 'DDF_E0225'],
                     input_pt='data/A100/input.pt')]))
            (root/'data/R10/MANIFEST.json').write_text(json.dumps(dict(pairs=[
                dict(pair_index=0, generation_atom_count=34, pair_id='pair_00',
                     input=dict(path='data/R10/input.pt'))])))
            for panel, internal in [('DP-M', 'A100'), ('DP-E', 'R10')]:
                for paper, key in [('MolDuet', 'Full'), ('Write-only', 'N1'),
                                   ('No-pooling', 'N3'), ('End-fusion', 'LateFusion')]:
                    with self.subTest(panel=panel, model=paper):
                        self.assertEqual(build(root, panel, paper), build(root, internal, key))
            self.assertEqual(build(root, 'DP-E')[0]['condition_id'], 'R10_pair_00')
            self.assertEqual(build(root, 'DP-M')[0]['condition_id'], 'DDF_E0154__DDF_E0225__N34')

    def test_aliases_preserve_checkpoint_and_directory_keys(self):
        self.assertEqual(model_key('Unadapted'), 'N2')
        self.assertEqual(model_key('End-fusion'), 'LateFusion')
        self.assertEqual(ablation_directory('End-fusion'), 'N4')
        self.assertEqual(panel_key('DualPocket-Experimental'), 'R10')
        for invalid in ('DP-X', 'RTX4090'):
            with self.assertRaises(ValueError): panel_key(invalid)

    def test_total_and_per_atom_energy_have_distinct_display_names(self):
        self.assertEqual(METRIC_NAMES['strain'], 'MMFF94s local relaxation energy')
        self.assertEqual(METRIC_NAMES['strain_per_heavy_atom'],
                         'MMFF94s local relaxation energy per heavy atom')


if __name__ == '__main__':
    unittest.main()
