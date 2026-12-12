# Saved output tensors and molecular decoding

Eight coordinate-generator `raw_outputs_*.zip` assets cover **18,560 attempts**, including failed
reconstructions and chemically invalid outputs. Each method has 2,000 DP-M and
320 DP-E attempts. Molecular objects and SDF exports are supplied separately.
Graph-GA's DP-E search records and 320 selected outputs are distributed in
`GraphGA_search.zip` and the current molecular-structure assets; its CPU search
operates on molecular graphs.

The arrays are lossless exports of the saved generation outputs in **NPZ + JSON**:
array values, dtypes, shapes, scalar metadata, tuple/list structure and original field names
are retained. `numpy.load(..., allow_pickle=False)` reads the numerical payload.
Reading and decoding these exports uses NumPy and the CPU chemistry packages
listed below.

## Files and identifiers

Download one method, for example:

```bash
python scripts/fetch_assets.py --asset raw_outputs_MolDuet.zip --extract
```

The download helper follows each asset's `release_tag` in
[`release_assets.json`](../release_assets.json), which selects the source Release
for each file.

Each archive extracts under `results/raw_outputs/<model>/`. Internal model keys
remain `Full` (MolDuet) and `LateFusion` (End-fusion), matching `results/attempts/` and the
native structure archive. Every `index.json` contains exactly 2,320 unique attempt
IDs. All file paths in the index are relative to the repository root.

- `tensors.npz`: all saved arrays for one output record, using `array_0000`, etc.
- `metadata.json`: `schema_version: 1` and the original saved dictionary under
  `raw`. An array placeholder specifies `$array`, NumPy `dtype`, `shape`, and
  `source_type`. `$tuple` preserves tuples; `$numpy_scalar` preserves scalar dtype.
- `index.json`: attempt ID, dataset, zero-based pair/replicate indices, tensor
  and metadata paths, target sides, and the archive's `native_valid` outcome.

The six FLOWR-family settings and FuseDiff store one record per attempt.
DualDiff retains **110 original batches**: 100 batches of 20 DP-M attempts and
10 batches of 32 DP-E attempts. Its index supplies `batch_index` and the original
`transform_A_to_B` for each attempt. Thus 16,350 saved records cover 18,560
attempts. Each batch retains its original attempt ordering.

## Read a record

```python
import json
from pathlib import Path
from evaluation.raw_outputs import read_record, repository_path

root = Path.cwd()  # run from the checkout root
index = json.loads((root / "results/raw_outputs/Full/index.json").read_text())
row = index["attempts"][0]
raw = read_record(repository_path(root, row["tensors"]),
                  repository_path(root, row["metadata"]))
print(raw["graph"]["atomics"].shape, raw["coordinates"][0].dtype)
```

`read_record` restores arrays as NumPy arrays, while preserving the original
dictionary/list/tuple structure. Original array types are recorded in the JSON.
It checks declared dtype/shape, finite tensor values, and complete one-to-one
array references. The NPZ/JSON schema and vocabularies are also available in
`data/raw_output_schema.json`.

## FLOWR-family fields

These fields apply to MolDuet, Write-only, Unadapted, No-pooling, End-fusion and SimpleFusion. `N` is the
number of atoms and the batch dimension is one.

| Field | Shape / meaning |
|---|---|
| `graph.atomics` | `[1,N,15]`, final categorical atom one-hot states |
| `graph.charges` | `[1,N,8]`, final categorical formal-charge one-hot states |
| `graph.bonds` | `[1,N,N,5]`, final categorical bond one-hot states |
| `coordinates` | List of `[1,N,3]` arrays in the original target frames, in angstroms |
| `mask` | `[1,N]`, real-atom mask |
| `probabilities`, `decoding_probabilities` | Saved atom/charge/bond probability arrays |
| `initial_joint_prior` | Original saved prior arrays, including coordinates and categorical states |
| `prior_rng_before`, `prior_rng_after` | Saved NumPy/Python/PyTorch RNG states, where present |
| `seed_receipt`, `eval_seed`, `selected_prior_side` | Original sampling-seed and selected-side metadata, where present |
| `trajectory` | Saved step diagnostics; not all intermediate neural activations or coordinate trajectories |
| `behavior`, `version`, `ablation_version` | Original implementation identifiers and sampling settings |

Read the **final `graph` states** to reconstruct the sampled molecule. The
probability arrays are retained scientific outputs and are not substituted for
the realized categorical draw. Saved implementation identifiers are preserved;
the index and [`MODELS.md`](MODELS.md) identify the experimental setting.

Atom classes, in order: `<PAD>, H, B, C, N, O, F, Si, P, S, Cl, Se, Br, I, Bi`.
Charge classes: `<PAD>, 0, +1, +2, +3, -1, -2, -3`.
Bond classes: `0` absent, `1` single, `2` double, `3` triple, `4` aromatic.
Decode with argmax and the strict lower triangle of the bond matrix. No valence
repair, hydrogen addition, embedding or coordinate optimization is applied.

Unadapted has one native coordinate branch. Its index's `target_sides` identifies the
selected target (A = 0, B = 1); `side_0.bin` means native branch zero, not always
target A. SimpleFusion's two coordinates have already been mapped back from
the shared aligned frame. Do not apply an additional transform to either.

## Baseline fields

**FuseDiff:** `node_logits [N,16]`, `edge_logits [E,5]`, `ij [2,E]`, and
`coords_0/coords_1 [N,3]`, where `E=N(N-1)/2`. The saved node/edge scores are
decoded with the original softmax/argmax rule. `ij` supplies the original
half-edge indices. Atom classes `(element, aromatic)` are:

```text
0 H,false; 1 B,false; 2 C,false; 3 C,true; 4 N,false; 5 N,true;
6 O,false; 7 O,true; 8 F,false; 9 P,false; 10 P,true;
11 S,false; 12 S,true; 13 Cl,false; 14 Br,false; 15 I,false
```

Edge classes are absent/single/double/triple/aromatic. Reconstruction uses the
official predicted-edge routine and its aromaticity and valence rules in
[`fusediff_reconstruct.py`](../third_party/raw_decoders/fusediff_reconstruct.py).

**DualDiff:** `pos [B,N,3]`, `v [B,N]`, and batch metadata `seed`, `steps`,
`batchsize`, `atom_count`, `seconds`. Its `add_aromatic` atom vocabulary is:

```text
0 H,false; 1 C,false; 2 C,true; 3 N,false; 4 N,true; 5 O,false;
6 O,true; 7 F,false; 8 P,false; 9 P,true; 10 S,false;
11 S,true; 12 Cl,false
```

The decoder reconstructs bonds from the coordinates using float64 at the
OpenBabel interface. The current evaluation policy, `official_baseline_paths_20261027_v3`,
uses RDKit 2024.03.4 and the official evaluator's specific valence rule: when
sanitization identifies an N atom with explicit valence 4, that atom receives
formal charge +1 and the molecule is sanitized again. This is a single targeted
retry; successful sanitization and a connected graph determine chemical validity.

`pos` is in target B's aligned frame; target A is obtained with the inverse of
`transform_A_to_B`. These are two rigidly related poses of one internal conformer.
The V3 output writer stores all molecule properties and double-precision
coordinates. The archive replay writer uses RDKit's default binary coordinate
precision, float32.

## Fixed CPU decoding environments

Run the commands from the repository root. The examples use Bash on Linux
(including WSL), Python 3.12 and separate CPU environments for the following
decoding policies.

For the FLOWR family and FuseDiff:

```bash
python3.12 -m venv .venv-raw
source .venv-raw/bin/activate
python -m pip install -r environment/raw-decode-requirements.txt
python scripts/fetch_assets.py --asset raw_outputs_MolDuet.zip --extract
python scripts/decode_raw_outputs.py --model MolDuet
python scripts/fetch_assets.py --asset raw_outputs_N2.zip --extract
python scripts/decode_raw_outputs.py --model Unadapted
python scripts/fetch_assets.py --asset raw_outputs_FuseDiff.zip --extract
python scripts/decode_raw_outputs.py --model FuseDiff
```

For current DualDiff evaluation, use **Linux** (including WSL):

```bash
python3.12 -m venv .venv-raw-dualdiff-v3
source .venv-raw-dualdiff-v3/bin/activate
python -m pip install -r environment/raw-decode-dualdiff-v3-requirements.txt
python scripts/fetch_assets.py --asset raw_outputs_DualDiff.zip --extract
python scripts/decode_raw_outputs.py --model DualDiff
```

`--decoder-version current` is the default. It selects `dualdiff-v3` for DualDiff
and the published native decoders for the FLOWR family and FuseDiff. The explicit
`--decoder-version dualdiff-v3` option selects the same DualDiff policy.
The pinned package `openbabel-wheel==3.1.1.22` supplies OpenBabel library 3.1.0.
The runtime checks Linux, the OpenBabel library version and RDKit 2024.03.4.

For an exact replay of the DualDiff native archive's decoding policy, select
`legacy` in its dedicated Linux environment:

```bash
python3.12 -m venv .venv-raw-dualdiff-archive
source .venv-raw-dualdiff-archive/bin/activate
python -m pip install -r environment/raw-decode-dualdiff-requirements.txt
python scripts/decode_raw_outputs.py --model DualDiff --decoder-version legacy
```

This archive policy uses RDKit 2025.03.6 and checks each reconstructed outcome
against the index's `native_valid` field. The current paper statistics use the
V3 objects and `chemical_valid` values in `results/attempts/DualDiff.jsonl`.

To decode a single attempt and write valid native binary structures:

```bash
python scripts/decode_raw_outputs.py --model MolDuet --attempt Full__A100_p000_r000 --output results/generated/raw_replay
```

Without `--output`, the command reads and decodes the requested records and prints
counts. With `--output`, valid molecules are written to
`<output>/<attempt_id>/side_<index>.bin`. Use a dedicated destination for each
decoding policy.

The Python API in [`evaluation/raw_outputs.py`](../evaluation/raw_outputs.py)
provides:

- `decode_dualdiff_v3(raw, batch_index=..., transform_A_to_B=...)`: current
  DualDiff molecules and policy metadata.
- `decode_attempt(raw, model, batch_index=..., transform_A_to_B=...)`: FLOWR-family
  and FuseDiff native decoding, or DualDiff archive decoding. The internal model
  keys are `Full` for MolDuet and `LateFusion` for End-fusion.
- `assess_molecule(mol)`: chemical validity, recorded molecular identity and
  separate stereochemical observations.

## Molecular objects and evaluation eligibility

Chemical validity requires successful RDKit sanitization and a nonempty connected
graph; a multi-branch attempt requires these conditions for every decoded branch.
The validity assessment retains recorded stereo labels. Its separate diagnostics
report potential stereo elements, label completeness and labels perceived from
3D coordinates. Unspecified stereo is eligible for chemical statistics and Dock;
supported paired-native identity is assessed separately for the corresponding
joint endpoints in [`DATA_AND_METRICS.md`](DATA_AND_METRICS.md).

The raw index's `native_valid` field records the outcome under that archive's
decoding policy. Current evaluation eligibility is recorded as `chemical_valid`
in `results/attempts/*.jsonl`. For these eight tensor-generating methods,
hit rate per attempt uses the full scheduled attempt set; hit rate per valid molecule uses all chemically
valid attempts, including Dock failures. Graph-GA uses its 320 final evaluation
slots and the chemically valid outputs in those slots, respectively.

Current DualDiff objects are available from `current_molecule_structures.zip`
under `results/structures/decoded_current/DualDiff/<attempt_id>/side_<index>.bin`.
The same asset includes Graph-GA's selected molecular identities. The other
methods' native objects are in `native_structures.zip`; the analysis inputs
reference the appropriate object for each record. Corresponding SDF assets are
`current_molecule_structures_sdf.zip` and `native_structures_sdf.zip`.

For SDF exports carrying `native_non_tetrahedral_atoms`, use
`scripts.export_native_sdf.read_native_sdf(record_bytes)` to recover the listed
non-tetrahedral centers from the retained coordinates and verify the complete
identity against `native_isomeric_smiles`. Graph-GA SDFs provide 2D depictions of
the selected molecular identities.

## LaMGen token outputs

`raw_outputs_LaMGen.zip` adds 2,320 attempts, giving 20,880 generative attempts
across nine settings. It extracts to `results/raw_outputs/LaMGen/`. Each attempt
contains `raw.json` (the generated token strings/IDs, prompt, stop condition and
seed), `tokens.npz` (int64 prompt and sampled token IDs), `result.json`
(reconstruction outcome), and available graph/free-conformer binaries. The
index has repository-root-relative paths for every attempt. Free-conformer
coordinates are retained in double precision. The
[LaMGen guide](../baselines/lamgen/README.md#decode-and-evaluate-saved-attempts)
provides the CPU reconstruction command and its external torsion-code dependency.
