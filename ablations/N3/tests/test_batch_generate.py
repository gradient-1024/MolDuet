"""N3 training checkpoint serialization through the batch CLI preflight."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from molduet_abl.training import checkpoint
from dualflow.train import EMA

ROOT = Path(__file__).resolve().parents[3]


class TrainingToInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        config = json.loads((ROOT / "ablations/N3/configs/S0_B7.json").read_text())
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        ema = EMA(model, config["stages"][1]["ema_decay"])
        self.saved = checkpoint(model, optimizer, scheduler, ema, config,
                                stage=1, next_step=config["stages"][1]["max_steps"])
        source = self.directory / "input.pt"
        torch.save(dict(atom_count=2, pockets=[{}, {}],
                        centers=[torch.zeros(3), torch.zeros(3)]), source)
        requests = [dict(request_id="N3_CPU_fixture", condition_id="fixture_A__B__N2",
                         replicate=0, atom_count=2, input_path="input.pt",
                         input_sha256=hashlib.sha256(source.read_bytes()).hexdigest())]
        (self.directory / "requests.json").write_text(json.dumps(requests))
        # Preflight checks metadata and requests without loading backbone weights.
        torch.save({}, self.directory / "backbone_fixture.pt")

    def run_preflight(self, saved):
        path = self.directory / "checkpoint.pt"
        torch.save(saved, path)
        return subprocess.run([
            sys.executable, str(ROOT / "scripts/run_python.py"), "--ablation", "N3",
            "-m", "molduet_abl.batch_generate",
            "--checkpoint", str(path),
            "--backbone-init", str(self.directory / "backbone_fixture.pt"),
            "--requests", str(self.directory / "requests.json"),
            "--input-root", str(self.directory),
            "--output", str(self.directory / "outputs"), "--validate-only",
        ], cwd=ROOT, capture_output=True, text=True, timeout=90)

    def test_final_training_output_is_accepted_by_matching_inference_cli(self):
        result = self.run_preflight(self.saved)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Validated final EMA and 1 requests (1 inputs).", result.stdout)
        self.assertFalse((self.directory / "outputs").exists())

    def test_ema_export_without_optimizer_or_rng_state_is_accepted(self):
        saved = copy.deepcopy(self.saved)
        for name in ("model", "optimizer", "scheduler", "rng", "world", "bindings"):
            saved.pop(name)
        result = self.run_preflight(saved)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_other_family_and_incomplete_training_outputs_are_rejected(self):
        for field, value, message in (
            ("purpose", "molduet_ablation_training", "model family or purpose"),
            ("complete", False, "complete final stage-2 EMA"),
        ):
            with self.subTest(field=field):
                saved = copy.deepcopy(self.saved)
                saved[field] = value
                result = self.run_preflight(saved)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)


if __name__ == "__main__":
    unittest.main()
