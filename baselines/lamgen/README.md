# LaMGen on DP-M and DP-E

LaMGen conditions autoregressive molecular generation on two protein-sequence
representations. The benchmark uses 2,000 DP-M attempts and 320 DP-E attempts,
retaining every scheduled attempt. Each output contains SMILES and torsion
tokens; reconstruction supplies one free conformer for independent Dock searches
against the two receptors.

## Dependencies and inputs

Obtain the [official LaMGen source and `dual_target_ckpt`](https://github.com/cholin01/LaMGen)
and the [ESMC-6B encoder](https://huggingface.co/biohub/ESMC-6B) outside this
repository. Set the three external locations:

```bash
export LAMGEN_SOURCE=/path/to/LaMGen
export LAMGEN_CHECKPOINT=/path/to/dual_target_ckpt
export ESMC_WEIGHTS=/path/to/ESMC-6B
```

Use separate encoder and generation environments (Python 3.12.12 and 3.10.14,
respectively). The compatible encoder runtime uses PyTorch
2.11.0, `esm==3.4.1` and `transformers==4.57.6`; ESM's dependency metadata
requires PyTorch `>=2.11,<2.12`. Generation uses PyTorch
2.5.1, `transformers==4.24.0`, `tokenizers==0.13.3`, NumPy 1.26.4,
RDKit 2024.03.4 and NetworkX 3.4.2. The exact Python-package requirements are in
[`environment/lamgen-encoder-requirements.txt`](../../environment/lamgen-encoder-requirements.txt)
and [`environment/lamgen-generation-requirements.txt`](../../environment/lamgen-generation-requirements.txt).
CPU reconstruction also uses pandas and the official
`utils/smi_torsion_2_molobj.py` module.

Create a fresh encoder environment and install a PyTorch 2.11.0 build for the
host using the [official PyTorch version-specific installation instructions](https://docs.pytorch.org/get-started/previous-versions/).
GPU encoding requires a CUDA-enabled build and an NVIDIA driver compatible
with that build's CUDA runtime. The PyTorch 2.11 Linux wheels on PyPI use
[CUDA 13.0 by default](https://github.com/pytorch/pytorch/releases/tag/v2.11.0);
select a different official build when the host requires it. Then install the
complete dependency set and check it:

```bash
python -m pip install -r environment/lamgen-encoder-requirements.txt
python -m pip check
python -m unittest discover -s baselines/lamgen/tests -p 'test_encoder.py' -v
```

For a CPU-only environment check, first install
`python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`,
then run the three commands above. The test saves and loads a locally initialized,
reduced-width ESMC model and checks BOS/EOS tokenization, BF16 weights/RoPE and
FP32 final LayerNorm without downloading any model weights. It does not validate
the full pretrained ESMC-6B outputs or reproduce the released embeddings. The
generation environment retains its separate PyTorch 2.5.1 requirement.

Dock uses RDKit 2024.03.4, OpenBabel 3.1.0, the Python 3 AutoDockTools
`Utilities24/prepare_ligand4.py` entry point and Vina 1.2.7 in the same Python
environment. `evaluate.py --validate-only` checks this toolchain and all prepared
receptor inputs. Set `PYTHONPATH` to the external AutoDockTools installation if
it is supplied as a source checkout. The command works with ordinary Linux CPU
processes; each Vina call uses one CPU.

```bash
python scripts/fetch_assets.py --asset receptors_references_alignment.zip --extract
python scripts/fetch_assets.py --asset raw_outputs_LaMGen.zip --extract
python scripts/fetch_assets.py --asset LaMGen_data.zip --extract
python scripts/fetch_assets.py --asset Dock_LaMGen.zip --extract
```

`data/lamgen/protein_inputs.json` contains the exact amino-acid inputs. Canonical
sequences up to 1,536 residues are retained in full; longer proteins use the
listed contiguous functional-domain intervals. These inputs cover all DP-M
and DP-E pairs. Crops apply to 21 DP-M pairs and no DP-E pairs.

## Encode and sample

In the encoder environment:

```bash
python baselines/lamgen/encode.py --weights "$ESMC_WEIGHTS" \
  --devices cuda:0,cuda:1 --output runs/lamgen/embeddings
```

The encoder uses BF16 weights, residuals and RoPE with FP32 final LayerNorm.
Its final post-LayerNorm representation retains BOS/EOS and has shape
`[sequence_length + 2, 2560]`. Two protein arrays are zero-padded to their
larger length for each molecular-generation request.

In the generation environment:

```bash
python baselines/lamgen/generate.py --official-root "$LAMGEN_SOURCE" \
  --checkpoint "$LAMGEN_CHECKPOINT" --embeddings runs/lamgen/embeddings \
  --output runs/lamgen/generation --validate-only
python baselines/lamgen/generate.py --official-root "$LAMGEN_SOURCE" \
  --checkpoint "$LAMGEN_CHECKPOINT" --embeddings runs/lamgen/embeddings \
  --output runs/lamgen/generation --device cuda:0
```

For two independent GPU workers, run the second command with `--shards 2` and
`--shard-index 0 --device cuda:0` or `--shard-index 1 --device cuda:1`.
The shared manifest fixes per-attempt seeds: `31000000 + 100*p + r` on DP-M
and `32000000 + 100*p + r` on DP-E, for zero-based pair `p` and replicate `r`.
Sampling uses batch size one, FP32 logits, temperature 1, unrestricted
multinomial token draws and at most 195 new tokens. Generation stops at EOS or
the token budget. Molecular atom count follows the generated SMILES.

## Decode and evaluate saved attempts

```bash
python baselines/lamgen/decode.py --official-root "$LAMGEN_SOURCE" \
  --raw results/raw_outputs/LaMGen --output runs/lamgen/reconstruction
python baselines/lamgen/evaluate.py --generation results/raw_outputs/LaMGen \
  --output runs/lamgen/dock --workers 8 --validate-only
python baselines/lamgen/evaluate.py --generation results/raw_outputs/LaMGen \
  --output runs/lamgen/dock --workers 8
```

Reconstruction parses SMILES and the generated torsions, runs seeded
`EmbedMultipleConfs(numConfs=1)`, and applies torsions in the official order.
Missing torsions receive zero radians; surplus values are truncated. Zero-rotor
molecules retain their embedded conformer. The generated graph and free conformer
are stored as RDKit binaries, with double-precision conformer coordinates.

Chemical validity requires a nonempty, sanitized, connected, radical-free graph.
Valid graphs with unsuccessful conformer reconstruction remain in the chemical
property population and hit rate per valid molecule denominator. Partially specified stereo is
admitted. A free conformer is converted from SDF to OpenBabel MOL2, then to
PDBQT with AutoDockTools `-A hydrogens`. Both searches use the shared benchmark
receptors and reference-centred 20 Å cubes, exhaustiveness 8, nine poses and
the explicit per-side seeds in `data/lamgen/evaluation.json`.

MaxVina is the larger of the two best signed affinities. A dual-Dock score is
accepted when both scores are finite and MaxVina is at most +20 kcal/mol.
hit rate per attempt uses every scheduled attempt; hit rate per valid molecule uses every chemically valid
attempt. Their common numerator counts accepted candidates that improve on both
reference scores. The common score rule is in `data/BENCHMARK_POLICY.json`.

## Scientific records and statistics

| Files | Contents |
|---|---|
| `results/raw_outputs/LaMGen/` | All 2,320 raw token sequences, token-ID NPZ arrays, reconstruction outcomes and available graph/free-conformer binaries |
| `results/lamgen/` | Chemical properties, diversity, affinity, timing, protein inputs and MMFF94s energy-drop records |
| `results/docking/dock/LaMGen__*/` | Prepared SDF/MOL2/PDBQT, Dock poses, energy arrays and attempt outcomes |
| `results/attempts/LaMGen.jsonl` | One current affinity record per scheduled attempt |

The raw-output index uses repository-root-relative paths. Token IDs have int64
dtype. JSON retains the corresponding strings, prompt, stop condition and seed.
The records in `LaMGen_attempts.json` retain both unfiltered signed scores and
accepted-score fields, together with the chemical-admission decision.

```bash
python baselines/lamgen/metrics.py --output runs/lamgen/metrics
python baselines/lamgen/strain.py --analysis-dir analysis \
  --source-dir results/lamgen --output runs/lamgen/strain --workers 8
python scripts/fetch_assets.py --asset current_metrics.zip --extract
python analysis/summarize.py --verify --output runs/analysis/summary.json
python analysis/dock_sensitivity.py --output runs/analysis/dock_sensitivity.json
```

Whole-target-pair bootstrap intervals use 20,000 draws with seed 20261017.
MMFF94s energy-drop statistics use one generated free conformer per eligible
LaMGen attempt and the admission rules in `LaMGen_STRAIN_PROTOCOL.json`.
