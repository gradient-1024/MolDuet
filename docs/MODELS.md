# Model mapping and weights

| Paper name | Source | Configuration / meaning | Included trained weights |
|---|---|---|---|
| MolDuet | `molduet/` | `configs/MolDuet.json`; shared state and intermediate adapter exchange | Final stage-2 EMA only |
| Write-only | `ablations/N1/molduet_abl/` | `ablations/N1/configs/S0_B1.json`; disable intermediate read feedback while retaining the common chemical head | No |
| Unadapted | `ablations/N2/` | `configs/N2.json`; unadapted single-target FLOWR.ROOT; the selected native conformer is used for independent Dock against both receptors | External FLOWR.ROOT SPINDR checkpoint |
| No-pooling | `ablations/N3/molduet_abl/` | `ablations/N3/configs/S0_B7.json`; suppress target mean and absolute-difference pooling channels while retaining conditioned reads and the common chemical head | No |
| End-fusion | `ablations/N4/latefusion/` | End-fusion, same backbone/data/two-stage training | No |
| SimpleFusion | `ablations/SimpleFusion/simplefusion/` | Frozen FLOWR.ROOT, layerwise bilateral mean with cached alignment | External FLOWR.ROOT SPINDR checkpoint |
| DualDiff / FuseDiff | External baseline generators; saved-output decoders in `third_party/raw_decoders/` | Raw tensors and final comparison data are deposited | No baseline weights |
| Graph-GA | `baselines/graph_ga/` | DP-E molecular graph search with a dual-target Dock and QED objective; independent evaluation of 32 selected outputs per pair | Not applicable: non-neural search |

The actual training code indexes the two stages as 0 and 1, corresponding to
paper stages 1 and 2. The final checkpoint has `stage=1`, `next_step=18000`,
`complete=True`. Adapter training precedes selective decoder-tail fine-tuning.

`MolDuet_ema.pt` contains all 979 final model state tensors and the exact
configuration/behavior metadata used by the model. This inference checkpoint
stores the final EMA state and the model configuration required for sampling.

`MolDuet_backbone_init.ckpt` contains the 818 `native.*` tensors extracted from
that same MolDuet EMA, together with the original architecture hyperparameters.
The native loader uses it to construct the model before the full EMA is loaded
strictly.

The unadapted FLOWR.ROOT SPINDR checkpoint for training, Unadapted and SimpleFusion is
an external dependency supplied by the FLOWR.ROOT authors (see their
[checkpoint source](../upstream/flowr_root/README.md#checkpoints)). Pass its external
file path with `--official`. The model loader checks the architecture and state
tensor layout. The batch inference interface and
portable request schema are documented in [sampling](SAMPLING.md).

Unadapted's reusable interface is `ablations/N2/pretrained_single.py`, with the CLI in
`ablations/N2/generate.py` and protocol settings in `configs/N2.json`.
SimpleFusion's CLI takes a published alignment JSON, including the stored
`canonical_reference_side`, to reconstruct the same shared coordinate frame.
The CLI commands run locally and retain the requested generation budget.

## Molecular outputs and evaluation

MolDuet, FuseDiff, Write-only, No-pooling and End-fusion supply two native conformations for a shared
indexed graph. Their evaluation includes supported stereochemical identity,
native geometry and joint endpoints. DualDiff and SimpleFusion supply one
generated conformation with its recorded rigid mapping into each receptor frame;
Unadapted supplies the same selected native conformer to both receptor Dock runs.
These three routes retain the generated heavy-atom coordinates through ligand
preparation and use independent full Dock searches. The decoder, identity source,
hydrogen preparation, macrocycle policy and seed are specified in
[Dock routes](DOCK_ROUTES.md). Chemical validity,
hit rate per attempt, hit rate per valid molecule, MaxVina and molecular properties are evaluated according
to the populations in [data and metrics](DATA_AND_METRICS.md).

Graph-GA runs on CPUs and requires no learned model parameters. The released
configuration is `baselines/graph_ga/inputs/search_config.json`: population 128,
offspring 25, mutation probability 0.01 and a 512-evaluation budget per DP-E pair,
including the 128 initial evaluations. The objective is
`max(VinaA, VinaB) + 10 * (1 - QED)`. Eligible evolved candidates are ranked for
32 final slots per pair, then embedded and docked with independent final seeds.
Its 320 selected outputs form the reported DP-E evaluation population. Search
records are supplied by `GraphGA_search.zip`, and final poses by
`Dock_GraphGA.zip`. See [selection and metric definitions](DATA_AND_METRICS.md#graph-ga-search-and-final-selection)
and [execution commands](INSTALLATION.md).

## LaMGen

LaMGen uses the authors' external `dual_target_ckpt` and ESMC-6B protein encoder.
Its adapter, input manifests, sequence rules and exact execution commands are in
[`baselines/lamgen/`](../baselines/lamgen/README.md). Each generated SMILES/torsion
sequence defines one graph and, when reconstruction succeeds, one free conformer.
It supplies 2,000 DP-M and 320 DP-E attempts. Model architecture files and weights
are obtained from the original authors.

Paper-facing terminology and stable data identifiers are listed in
[nomenclature](NOMENCLATURE.md).
