"""Configuration validation for the N1 ablation."""
import json, unittest
from pathlib import Path
from molduet_abl.config import validate_config

class Configuration(unittest.TestCase):
    def test_unknown_intervention_rejected(self):
        path=Path(__file__).resolve().parents[1]/'configs/S0_B1.json'
        config=json.loads(path.read_text())
        config['architecture']['variant']='ST'
        with self.assertRaises(ValueError):validate_config(config)

if __name__=='__main__':unittest.main()
