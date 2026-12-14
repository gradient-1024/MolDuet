# MolDuet

**Joint dual-target molecular generation with pocket-specific conformations**

[Data and checkpoints](https://github.com/gradient-1024/MolDuet/releases/tag/v1.0.0) · [Installation](docs/INSTALLATION.md) · [MIT license](LICENSE)

![MolDuet architecture](docs/assets/architecture.png)

MolDuet adapts a pretrained single-target molecular generator for joint
dual-target generation: one shared molecular graph and two target-conditioned
coordinate trajectories. Shared node and edge states exchange chemical context
between the two pocket-conditioned pathways through intermediate interaction
adapters. A common chemical head predicts molecular identity, while each pathway
predicts its own coordinates.

This repository provides the FLOWR.ROOT-based implementation, final MolDuet EMA
parameters, DualPocket benchmark inputs (DP-M and DP-E), saved output tensors and CPU decoders, paired training
structures, evaluation and analysis programs, and numerical results.

## Contents

| Location | Contents |
|---|---|
| `molduet/`, `vendor/` | Model, objective, sampler and two-stage training code |
| `ablations/` | Write-only, Unadapted, No-pooling, End-fusion and SimpleFusion source |
| `baselines/lamgen/` | LaMGen protein encoding, sampling, token reconstruction, Dock and statistics |
| `baselines/graph_ga/` | Graph-GA search, independent final evaluation, operators and initial pool |
| `upstream/flowr_root/` | FLOWR.ROOT runtime and MIT license |
| `configs/`, `environment/` | Model configurations and runtime dependency specifications |
| `data/` | Benchmark indexes; structures and training inputs are supplied as Release assets |
| `results/attempts/` | 20,880 generation attempts and 320 selected Graph-GA evaluations |
| `results/current/` | Current affinity, chemistry and native-structure records, supplied by `current_metrics.zip` |
| `results/source_data/` | Numerical results and benchmark summaries |
| `analysis/`, `evaluation/`, `scripts/` | Statistics, structural analysis and execution entry points |
| `checkpoints/` | Weight roles, architecture and training configuration; weights are supplied as Release assets |

## Quick start

```bash
git clone https://github.com/gradient-1024/MolDuet.git
cd MolDuet
```

For CPU reproduction of the published metrics:

```bash
conda create -n molduet-analysis python=3.12 -y
conda activate molduet-analysis
python -m pip install -r environment/analysis-requirements.txt
python scripts/fetch_assets.py --asset current_metrics.zip --extract
python analysis/summarize.py --verify --output runs/analysis/summary.json
```

For generation, install the [generation environment](docs/INSTALLATION.md#generation-runtime)
and run the released EMA on a benchmark input:

```bash
python scripts/fetch_assets.py --asset MolDuet_weights.zip --asset R10_inputs.zip --extract
python scripts/build_sampling_requests.py --dataset DP-E --pair 0 --samples-per-pair 2 --output runs/requests.json
python scripts/run_python.py -m molduet.batch_generate --requests runs/requests.json --output runs/samples --device cuda:0
```

Full-panel generation, training, ablations and independent Dock evaluation are
described in the [installation guide](docs/INSTALLATION.md) and
[batch sampling guide](docs/SAMPLING.md).

## Reproduction resources

1. Follow [installation and execution](docs/INSTALLATION.md) to select the
   generation, evaluation or CPU analysis environment.
2. Download assets from the
   [current release](https://github.com/gradient-1024/MolDuet/releases/tag/v1.0.0).
   [`release_assets.json`](release_assets.json) selects each asset's release tag
   and extraction location, together with its byte count.
   The download helper checks the GitHub asset response and archive integrity
   before extraction.

   ```bash
   python scripts/fetch_assets.py --list
   python scripts/fetch_assets.py --asset current_metrics.zip --extract
   ```

3. With the CPU analysis environment active, reproduce the current numerical
   summaries:

   ```bash
   python analysis/summarize.py --verify --output runs/analysis/summary.json
   ```

4. Use the [inference and training examples](docs/INSTALLATION.md) for model
   execution, [training data guide](docs/TRAINING_DATA.md) for paired inputs, and
   [analysis guide](analysis/README.md) for bootstrap statistics, molecular
   properties and structural comparisons.

The [batch sampling guide](docs/SAMPLING.md) uses the released final EMA with
portable DP-M/DP-E request lists. Training, Unadapted and SimpleFusion use an external
FLOWR.ROOT SPINDR checkpoint; its source, identity and file-path setup are
specified in the [installation guide](docs/INSTALLATION.md#training-and-ablation-code).

Commands run from the repository root unless a `cd` is shown. Released scientific
data paths are relative to the repository root, independent of the JSON file's
location. Download and extract the full asset selection with:

```bash
python scripts/fetch_assets.py --all --extract
```

Download caches are grouped by release tag under `downloads/`. To update data in
an existing checkout, explicitly allow replacement of files belonging to the
selected archives:

```bash
python scripts/fetch_assets.py --all --extract --replace-existing
```

## Experiment scope and results

The nine generative settings are MolDuet, FuseDiff, DualDiff, LaMGen, Write-only, Unadapted,
No-pooling, End-fusion and SimpleFusion. Each has **2,000 DP-M + 320 DP-E = 2,320 attempts**;
all 20,880 attempts, including failures, are retained. Saved tensors, molecular
objects, candidate and reference Dock records, raw/local pose scores and alignment
transforms support the associated analyses.

Graph-GA is a CPU-based graph-search baseline on DP-E. For each of ten target
pairs, it evaluates 128 initial identities and at most 384 evolved candidates,
then selects up to 32 eligible evolved candidates for independent final
evaluation. Its 5,120 search evaluations and 320 selected outputs are recorded
separately. The complete selection rule is in
[metric definitions](docs/DATA_AND_METRICS.md#graph-ga-search-and-final-selection).

| Panel | Method | Valid outputs | dual hits | hit rate per attempt (%) | hit rate per valid molecule (%) | Mean MaxVina |
|---|---|---:|---:|---:|---:|---:|
| DP-M | MolDuet | 1,941 | 1,052 | 52.60 | 54.20 | -8.551 |
| DP-M | FuseDiff | 856 | 455 | 22.75 | 53.15 | -8.499 |
| DP-M | DualDiff | 1,787 | 573 | 28.65 | 32.06 | -7.945 |
| DP-M | LaMGen | 1,873 | 488 | 24.40 | 26.05 | -7.142 |
| DP-E | MolDuet | 310 | 125 | 39.06 | 40.32 | -9.101 |
| DP-E | FuseDiff | 156 | 59 | 18.44 | 37.82 | -8.842 |
| DP-E | DualDiff | 293 | 99 | 30.94 | 33.79 | -8.495 |
| DP-E | LaMGen | 291 | 44 | 13.75 | 15.12 | -7.524 |
| DP-E | Graph-GA | 320 | 63 | 19.69 | 19.69 | -8.247 |

A dual hit has a successful Dock score lower than the corresponding reference
ligand on **both** targets. hit rate per attempt divides the hit count by all scheduled
generation attempts (2,000 on DP-M; 320 on DP-E). For Graph-GA it uses the 320
planned final evaluation slots. hit rate per valid molecule divides the same hit count by all
chemically valid outputs, including valid outputs with unsuccessful Dock.
MaxVina is the larger of the two signed Dock scores, in kcal mol⁻¹; its mean
uses chemically valid attempts with two finite scores and MaxVina ≤ +20 kcal/mol.
Lower values are favourable. Score-domain failures remain in the applicable dual hit
denominators. Sensitivity summaries use the same rule at +10 and +50 kcal/mol.

See [data and metrics](docs/DATA_AND_METRICS.md) for the ablation results,
stereochemical evidence, geometry checks and joint endpoints.

The eight native geometry checks can be rebuilt on CPU from the released
molecular binaries and prepared receptor PDBs with
[`analysis/rebuild_native_geometry.py`](analysis/rebuild_native_geometry.py).
The [coordinate reconstruction guide](analysis/STRUCTURAL_AND_FIGURES.md#rebuild-native-geometry-from-coordinates)
provides the input assets, complete command and downstream statistical validation.

LaMGen uses full or domain-cropped protein sequences, autoregressive SMILES/torsion
outputs and independent dual-receptor Dock. Its [execution and data guide](baselines/lamgen/README.md)
provides the input manifests, external model dependencies and reproduction commands.

## Models and saved outputs

The two files in `MolDuet_weights.zip` derive from the same final
stage-2 EMA: `MolDuet_ema.pt` contains the complete model, and
`MolDuet_backbone_init.ckpt` supplies its fine-tuned backbone for model
construction. Training, Unadapted and SimpleFusion use the external unadapted
FLOWR.ROOT checkpoint specified by `--official`.

See [model and ablation mapping](docs/MODELS.md) for model roles, and
[raw tensors and decoding](docs/RAW_OUTPUTS.md) for array fields, vocabularies,
decoder environments and molecular reconstruction commands.

Model and benchmark terminology and stable data identifiers are listed in
[nomenclature](docs/NOMENCLATURE.md).

## Citation

If you use MolDuet, please cite the [bioRxiv preprint](https://www.biorxiv.org/content/10.64898/2026.12.10.772799v1).

```bibtex
@article{molduet2026,
  author = {You, Zhongyu and Wang, Rubo and Gao, Xingyu and Zhao, Peilin},
  title = {{MolDuet}: Joint dual-target molecular generation with pocket-specific conformations},
  year = {2026},
  journal = {bioRxiv},
  doi = {10.64898/2026.12.10.772799},
  url = {https://www.biorxiv.org/content/10.64898/2026.12.10.772799v1}
}
```

## License and acknowledgements

Original source code is released under the [MIT License](LICENSE). MolDuet builds
on [FLOWR.ROOT](https://github.com/jule-c/flowr_root). We thank the authors of
[FuseDiff](https://github.com/SYSUWuJL/FuseDiff),
[DualDiff](https://github.com/zhouxiangxin1998/DualDiff),
[LaMGen](https://github.com/cholin01/LaMGen) and
[Graph-GA](https://github.com/jensengroup/GB_GA) for their implementations.
Included third-party software retains its original license; see
[third-party notices](THIRD_PARTY_NOTICES.md). Scientific material sources and
distribution are described in [data availability](docs/DATA_AVAILABILITY.md).
