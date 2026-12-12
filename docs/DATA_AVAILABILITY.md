# Data and checkpoints

The [v1.0.0 release](https://github.com/gradient-1024/MolDuet/releases/tag/v1.0.0)
contains the scientific assets selected by `release_assets.json`.

| Asset group | Purpose |
|---|---|
| `MolDuet_weights.zip` | Final stage-2 EMA and its backbone initialization |
| `A100_inputs.zip`, `R10_inputs.zip` | DP-M and DP-E benchmark pocket inputs |
| `training_metadata.zip`, `training_structures.zip` | Paired training indexes and structures |
| `raw_outputs_*.zip` | Saved generation tensors and decoder metadata |
| `Dock_*.zip`, `receptors_references_alignment.zip` | Candidate scores and fixed evaluation inputs |
| `current_metrics.zip`, `analysis_inputs.zip` | Numerical tables and coordinate-derived measurements |
| `native_structures*.zip`, `current_molecule_structures*.zip` | Molecular objects and SDF representations |
| `LaMGen_data.zip`, `GraphGA_search.zip` | Baseline-specific generated outputs and search data |

Use `python scripts/fetch_assets.py --list` to inspect each extraction target,
and `--asset NAME --extract` to download individual assets. Public release
downloads do not require a GitHub account. `GITHUB_TOKEN` is optional for users
who need a higher GitHub API rate limit.

The two MolDuet checkpoint files contain the same final training state: the EMA
provides the full inference model, and the backbone file constructs its native
FLOWR.ROOT component. Training and the Unadapted/SimpleFusion controls use the
upstream checkpoint described in [installation](INSTALLATION.md).
External baseline pretrained weights are obtained from their respective authors.

Protein structures, sequences and reference ligands retain their PDB, UniProt,
BindingNet and source-study accessions. Source-specific attribution and reuse
terms apply to these materials. The training subset and source distribution are
described in [training data](TRAINING_DATA.md). The experimental targets and source accessions are listed in the
[DP-E construction manifest](../data/R10/original_construction_manifest.json).

The MIT license covers original source code. Third-party software keeps its
original notices. Scientific assets retain their source attribution and terms.
