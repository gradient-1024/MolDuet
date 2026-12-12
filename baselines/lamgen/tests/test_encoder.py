"""Native ESMC checkpoint/API and precision smoke test without external weights.

Run in the separate lamgen-encoder-requirements.txt environment.
"""
import importlib.metadata
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from packaging.requirements import Requirement
import torch
from esm.models.esmc.config import EsmcConfig
from esm.models.esmc.layers import EsmcRotaryEmbedding
from esm.models.esmc.model import EsmcModel
from esm.models.esmc.tokenizer import EsmcTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import encode


class EncoderRuntimeTests(unittest.TestCase):
    def test_declared_torch_satisfies_native_esm_dependency(self):
        requirements = encode.REPOSITORY / 'environment/lamgen-encoder-requirements.txt'
        torch_pin = next(Requirement(line) for line in requirements.read_text().splitlines()
                         if line.startswith('torch=='))
        version = importlib.metadata.version('torch')
        self.assertIn(version, torch_pin.specifier)
        esm_torch = next(Requirement(line) for line in importlib.metadata.requires('esm')
                         if Requirement(line).name == 'torch')
        self.assertIn(version, esm_torch.specifier)

    def test_native_checkpoint_loading_and_bf16_fp32_final_norm(self):
        previous_threads = torch.get_num_threads()
        previous_grad = torch.is_grad_enabled()
        self.addCleanup(torch.set_num_threads, previous_threads)
        self.addCleanup(torch.set_grad_enabled, previous_grad)
        torch.set_num_threads(1)
        # Keep the production depth while reducing width for a small CPU fixture.
        torch.manual_seed(41)
        native = EsmcModel(EsmcConfig(hidden_size=32, num_attention_heads=4,
                                     num_hidden_layers=80)).eval()
        expected = {key: value.to(torch.bfloat16).clone()
                    for key, value in native.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            native.save_pretrained(directory)
            EsmcTokenizer().save_pretrained(directory)
            del native
            # The only relaxed 6B check is feature width; production remains 2560.
            with patch.object(encode, 'FEATURE_WIDTH', 32), \
                    patch.object(EsmcRotaryEmbedding, '_apply', EsmcRotaryEmbedding._apply):
                model, tokenizer, device, placement = encode.load_encoder(directory, 'cpu')
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, expected[key]), key)
                self.assertTrue(all(p.dtype == torch.bfloat16 for p in model.parameters()))
                rotary = [module for module in model.modules()
                          if isinstance(module, EsmcRotaryEmbedding)]
                self.assertEqual(len(rotary), 80)
                self.assertTrue(all(module.inv_freq.dtype == torch.bfloat16 for module in rotary))
                dtypes = []
                hook = model.transformer.norm.register_forward_hook(
                    lambda _module, inputs, output: dtypes.append((inputs[0].dtype, output.dtype)))
                self.addCleanup(hook.remove)
                features = encode.run_encoder(model, tokenizer, device, 'MKTAYI')
                repeated = encode.run_encoder(model, tokenizer, device, 'MKTAYI')
                self.assertEqual(features.shape, (8, 32))
                self.assertEqual(features.dtype, np.float32)
                self.assertTrue(np.isfinite(features).all())
                self.assertTrue(np.array_equal(features, repeated))
                self.assertEqual(dtypes, [(torch.bfloat16, torch.float32)] * 2)
                self.assertEqual(placement['embed'], 'cpu')
                self.assertEqual(placement['transformer.norm'], 'cpu')


if __name__ == '__main__':
    unittest.main()
