# Installation and reproduction

Run commands from the repository root unless a command explicitly changes the
directory. The examples use a Bash shell on Linux. Generated outputs are written
under `runs/` or `results/generated/`.

## Download scientific assets

`release_assets.json` selects the data and weights for the current code. Each
asset specifies its own Release tag, byte count and extraction directory.
The helper checks the GitHub asset response and ZIP CRC before extraction,
including for cached downloads. Scientific JSON/JSONL files use UTF-8 and LF line endings.
Public assets can be downloaded without authentication. Set `GITHUB_TOKEN`
only when an authenticated API rate limit is needed.

```bash
python scripts/fetch_assets.py --list
python scripts/fetch_assets.py --asset current_metrics.zip --extract
```

Downloads are cached under `downloads/<release-tag>/`. A cached archive that
does not match the selected asset is downloaded and checked before replacement.
Identical files can be
extracted repeatedly. To replace existing files belonging to a selected asset,
use `--replace-existing` together with `--extract`:

```bash
python scripts/fetch_assets.py --asset current_metrics.zip --extract --replace-existing
```

The replacement applies to that archive's members; other files are retained.
Use `--asset` more than once to select several assets, or `--all` for all assets
listed in the manifest.

## Reproduce statistics on CPU

The analysis environment uses Python 3.12, NumPy 1.26.4 and RDKit 2024.3.4,
with the scientific dependencies pinned in
`environment/analysis-requirements.txt`.

```bash
conda create -n molduet-analysis python=3.12 -y
conda activate molduet-analysis
python -m pip install -r environment/analysis-requirements.txt
python -m pip check
python scripts/fetch_assets.py --asset current_metrics.zip --extract
python analysis/summarize.py --verify --output runs/analysis/summary.json
python analysis/bootstrap.py --verify --output runs/analysis/bootstrap
python analysis/chemical_space.py --output runs/analysis/chemistry
python analysis/structural.py --output runs/analysis/native \
  --verify-against results/current/native
```

The summary covers 20,880 generation attempts from nine settings and 320
selected Graph-GA DP-E outputs, giving 21,200 evaluation slots in 19
method–dataset groups. It reports hit rate per attempt and hit rate per valid molecule with their respective
populations and the signed MaxVina scores. `--verify` compares the recomputed
summary or bootstrap with the released scientific result. Bootstrap uses 20,000
whole-target-pair draws with seed 20261017. The chemistry command recomputes
descriptors and diversity from the supplied molecular objects; the structural
command aggregates the supplied coordinate-derived evidence. Each directory
output in these examples must be new.

The same CPU environment runs `analysis/rebuild_native_geometry.py` to calculate
G01–G08 and their evidence from native coordinates and prepared receptor PDBs.
Download `native_structures.zip` and `receptors_references_alignment.zip` as well;
the [coordinate reconstruction commands](../analysis/STRUCTURAL_AND_FIGURES.md#rebuild-native-geometry-from-coordinates)
connect this output to the complete structural statistics and directory check.

### Analysis tests

Run metric and file-format tests in `molduet-analysis` (RDKit 2024.3.4):

```bash
conda activate molduet-analysis
python -m unittest discover -s tests -p 'test_native_*.py' -v
for test in benchmark_policy affinity_boundaries bootstrap chemical_metrics asset_paths release_paths sdf_export raw_outputs_revision; do
  python -m unittest discover -s tests -p "test_${test}.py" -v || exit 1
done
```

The generation tests below exercise the model architecture and objective in the
generation environment (RDKit 2025.3.6). Evaluation and Graph-GA tests use
`molduet-evaluation`, as shown in their respective sections. The scientific
analysis and evaluation version checks are part of the protocol.

## Generation runtime

Generation and training use Linux x86-64 and Python 3.12, PyTorch 2.5.1,
NumPy 1.26.4, RDKit 2025.3.6, Lightning 2.6.0, torch-geometric 2.7.0 and
tensordict 0.6.2. The complete dependency lock selects the PyPI PyTorch 2.5.1
CUDA 12.4 build. GPU execution requires a compatible NVIDIA driver; the inference
entry point also accepts `--device cpu`.

```bash
conda create -n molduet python=3.12 -y
conda activate molduet
python -m pip install -r environment/generation-linux-py312-lock.txt
python -m pip check
```

`environment/generation-requirements.txt` lists direct dependencies;
`generation-linux-py312-lock.txt` also pins transitive dependencies. The launcher
`scripts/run_python.py` sets the repository-local module paths for MolDuet and
the selected ablation.

Download the checkpoint package and an input panel, then run one sampling attempt:

```bash
python scripts/fetch_assets.py --asset MolDuet_weights.zip --extract
python scripts/fetch_assets.py --asset A100_inputs.zip --extract
python scripts/run_python.py scripts/infer_pair.py \
  --input data/A100/native_inputs/TEST_A001/input.pt \
  --condition-id example_A100_pair_000 --samples 1 \
  --output results/generated/example_A100_pair_000
```

The checkpoint asset supplies `checkpoints/MolDuet_ema.pt` and
`checkpoints/MolDuet_backbone_init.ckpt`. The example produces a request record,
one raw tensor result and reconstructed branch structures when decoding succeeds.
Sampling uses the named condition and replicate index to set the RNG sequence,
100 integration steps and restoration to each receptor's coordinate frame. All
requested attempts are retained, including reconstruction failures.

For a complete panel, use [batch sampling](SAMPLING.md). The batch and single-pair
entry points accept the released final EMA and use the same sampler.

## Training and ablation code

Obtain the external unadapted FLOWR.ROOT SPINDR generation-only checkpoint
from the [FLOWR.ROOT authors](../upstream/flowr_root/README.md#checkpoints).
Set its location outside the repository:

```bash
export FLOWR_ROOT_CHECKPOINT=/path/to/external/flowr_root_spindr.ckpt
```

Use this file path as `--official` for training, Unadapted and SimpleFusion.
The paired training metadata and prepared structures are provided in
`training_metadata.zip` and `training_structures.zip`; both extract into
`data/training_metadata/`. The structures cover all 11,794 required endpoints
using their original LMDB indices and PocketComplex bytes. See
[paired training data](TRAINING_DATA.md) for the split and indexing conventions.

The paper's two-worker training configuration can be launched as follows:

```bash
python scripts/fetch_assets.py --asset training_metadata.zip --extract
python scripts/fetch_assets.py --asset training_structures.zip --extract
python scripts/run_python.py scripts/check_training_data.py --decode-all
python scripts/run_python.py -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m molduet.train --config configs/MolDuet.json --stage 0 --output runs/stage0 \
  --official "$FLOWR_ROOT_CHECKPOINT" --data data/training_metadata
python scripts/run_python.py -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m molduet.train --config configs/MolDuet.json --stage 1 --output runs/stage1 \
  --init runs/stage0/last.pt --official "$FLOWR_ROOT_CHECKPOINT" \
  --data data/training_metadata
```

The `stage` indices 0 and 1 correspond to the paper's Stage 1 and Stage 2.
Use `--ablation Write-only`, `No-pooling` or `End-fusion` with `scripts/run_python.py` to select their
module paths. The training modules are `molduet_abl.train` for Write-only/No-pooling and
`latefusion.train` for End-fusion; configurations are in the matching ablation directory.

Unadapted and SimpleFusion use the unadapted checkpoint directly. SimpleFusion also
uses the supplied pocket alignment:

```bash
python scripts/fetch_assets.py --asset receptors_references_alignment.zip --extract
python scripts/run_python.py --ablation Unadapted ablations/N2/generate.py \
  --official "$FLOWR_ROOT_CHECKPOINT" \
  --input data/A100/native_inputs/TEST_A001/input.pt \
  --condition-id example_A100_pair_000 --samples 1 \
  --output results/generated/N2_example
python scripts/run_python.py --ablation SimpleFusion ablations/SimpleFusion/generate.py \
  --official "$FLOWR_ROOT_CHECKPOINT" \
  --input data/A100/native_inputs/TEST_A001/input.pt \
  --alignment data/evaluation_inputs/alignments/A100/pair_000.json \
  --condition-id example_A100_pair_000 --samples 1 \
  --output results/generated/SimpleFusion_example
```

Unadapted selects one pocket by replicate modulo two unless `--direction` is supplied.
SimpleFusion uses the archived transform and canonical reference side, retaining
failed alignments as failed attempts. The released DP-M/DP-E tensors provide the
prepared benchmark inputs. `data_preparation/build_a100.py` is the optional
construction entry point for a supplied module1_v2 source corpus.

## Evaluation runtime

Use a separate Linux/Python 3.11 environment with RDKit 2024.3.4, NumPy 1.26.4,
Vina 1.2.7 and Meeko 0.5.1. The requirements include pandas for Meeko's package
imports. The direct V3 dependencies are in
`environment/evaluation-v3-requirements.txt`; the complete evaluation lock also
pins their transitive dependencies.

```bash
conda create -n molduet-evaluation python=3.11 -y
conda activate molduet-evaluation
python -m pip install -r environment/evaluation-linux-py311-lock.txt
python -m pip check
python -m unittest discover -s evaluation/tests -v
```

`evaluation/frozen_v3.py` prepares a supplied coordinate-bearing molecular binary with RDKit
hydrogen addition and Meeko while retaining its heavy-atom coordinates and
performs Dock using the attempt's frozen receptor and seed. It accepts
`--molecule`, `--manifest`, `--input-root`, `--attempt`, `--side` and `--output`;
`--prepare-only` writes the prepared ligand. The manifest supplies `tasks` and
`receptors`, and receptor paths are resolved against `--input-root`.

`python -m evaluation.score_pose` evaluates a supplied PDBQT pose with
independent raw and bounded-local scoring branches. Add `--dock --dock-seed`
with the recorded seed for independent Dock evaluation. The Dock protocol uses
a 20 Å cube, exhaustiveness 8, nine poses and one CPU per Dock call. Use a new
output directory for each evaluation. See [data and metrics](DATA_AND_METRICS.md)
for molecule preparation routes and endpoint eligibility.

## Graph-GA on CPU

Graph-GA uses the evaluation environment and CPU workers. The DP-E configuration
is `baselines/graph_ga/inputs/search_config.json`: 128 initial population scores,
up to 384 further candidate scores per pair, mutation rate 0.01 and up to 32
selected offspring for independent final evaluation. Search minimizes
`max(Vina_A, Vina_B) + 10 * (1 - QED)`. Each Dock call uses one CPU; `--workers`
sets the number of concurrent scoring workers (1–30). The published run used 24.
These commands run on a local Linux CPU host without Slurm. On a cluster,
set `MOLDUET_REQUIRE_SLURM=1` in the submitted job to require a nonempty
`SLURM_JOB_ID` before scoring; leave it unset or set it to `0` for local runs.
This deployment setting applies to both search and final evaluation.

```bash
conda activate molduet-evaluation
python scripts/fetch_assets.py --asset receptors_references_alignment.zip --extract
python baselines/graph_ga/implementation/scoring_adapter.py validate \
  --manifest baselines/graph_ga/inputs/evaluation_manifest.json --environment
python -m unittest discover -s baselines/graph_ga/implementation -p 'test_*.py' -v
python baselines/graph_ga/implementation/graph_ga_search.py \
  --evaluation-manifest baselines/graph_ga/inputs/evaluation_manifest.json \
  --config baselines/graph_ga/inputs/search_config.json \
  --output runs/graph_ga/search --workers 24
python baselines/graph_ga/implementation/scoring_adapter.py final \
  --manifest baselines/graph_ga/inputs/evaluation_manifest.json \
  --selection runs/graph_ga/search/selection.json \
  --output runs/graph_ga/final --workers 24
```

The final command evaluates the frozen selection with the DP-E evaluation seeds.
The 320 final slots are the Graph-GA evaluation population. The released search
and final results are available as `GraphGA_search.zip` and `Dock_GraphGA.zip`;
their paper summaries are included in `current_metrics.zip`. Graph-GA requires
no GPU or model checkpoint. Selection and tie-breaking rules are specified in
[data and metrics](DATA_AND_METRICS.md).

## Raw tensor decoding and model tests

Raw-output decoding runs on CPU. The current DualDiff decoder is V3 and uses
`environment/raw-decode-dualdiff-v3-requirements.txt` in a separate Linux
environment. FLOWR-family and FuseDiff decoding use
`environment/raw-decode-requirements.txt`. The exact setup, fields and commands
are documented in [raw outputs](RAW_OUTPUTS.md).

In the generation environment, these model tests use small CPU fixtures:

```bash
conda activate molduet
python scripts/run_python.py -m unittest discover -s tests -p 'test_representation.py' -v
python scripts/run_python.py -m unittest discover -s tests -p 'test_objective.py' -v
python scripts/run_python.py -m unittest discover -s tests -p 'test_inference_requests.py' -v
python scripts/run_python.py --ablation Write-only -m unittest discover -s ablations/N1/tests -v
python scripts/run_python.py --ablation No-pooling -m unittest discover -s ablations/N3/tests -v
python ablations/SimpleFusion/verify_alignment.py
```

The alignment test uses `data/PAIR_RECEPTOR_INDEX.json` and the extracted
`receptors_references_alignment.zip` asset. For SimpleFusion's full pretrained
property checks, run `ablations/SimpleFusion/verify_architecture.py` through
`scripts/run_python.py --ablation SimpleFusion`, supplying `--official`,
`--input` and `--alignment`. `--output` optionally saves the result.

## LaMGen baseline

Use the separate [LaMGen execution guide](../baselines/lamgen/README.md) for
ESMC-6B encoding, autoregressive generation, CPU reconstruction and Vina evaluation.
`environment/lamgen-encoder-requirements.txt` and
`environment/lamgen-generation-requirements.txt` specify the separate model
runtimes. The released LaMGen results can be analysed in the common CPU
analysis environment without loading either model.
