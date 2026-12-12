# Reproduce the paper statistics

Run the commands below from the repository root in the Python 3.12 analysis
environment described in [`docs/INSTALLATION.md`](../docs/INSTALLATION.md):

```bash
python -m pip install -r environment/analysis-requirements.txt
python scripts/fetch_assets.py --asset current_metrics.zip --extract
```

`current_metrics.zip` supplies the explicit scientific inputs under
`results/current/`. The 19 method/panel groups contain 20,880 scheduled generation
attempts and 320 selected Graph-GA DP-E outputs. Metric populations and strict
definitions are in [`docs/DATA_AND_METRICS.md`](../docs/DATA_AND_METRICS.md).

## Affinity and dual hit

```bash
python analysis/summarize.py --output ../molduet-summary.json --verify
python analysis/bootstrap.py --output ../molduet-bootstrap --verify
```

These commands recompute validity, successful dual-Dock counts, signed MaxVina
means/medians and both dual hit percentages. Hit rate per attempt uses all scheduled attempts;
hit rate per valid molecule uses all chemically valid attempts, including unsuccessful Dock.
Graph-GA uses its 320 planned final evaluation slots and the valid selected
outputs, respectively. Both rates share the same hit count.

Bootstrap intervals use 20,000 whole-target-pair draws with seed 20261017 and
shared pair indices across methods. `--verify` compares the scientific values
with the released summaries. The bootstrap output directory must be new.

## Chemistry and diversity

```bash
python analysis/chemical_space.py --output ../molduet-chemistry
```

With RDKit 2024.03.4, this command recalculates descriptors for all 21,200
evaluation records from the molecular objects packaged in `current_metrics.zip`.
It produces per-attempt chemistry, molecular/scaffold counts, property summaries,
internal diversity and training-set similarity summaries. Properties use all
chemically valid source molecules; branch A represents paired-native outputs.
The output directory must be new. Supplying a `.json` output filename writes
only the summary, with intermediate calculations in a temporary directory.

## Native identity, geometry and conformations

```bash
python analysis/structural.py --output ../molduet-structural-results \
  --verify-against results/current/native
```

This recomputes endpoint membership, deduplication, qualified chemistry,
S/D/U rates, geometric summaries, conformational summaries, conditional MMFF94s relaxation-energy
statistics and their intervals from the released per-element/per-pose evidence.
The inputs include native identities and stereo certificates, eight geometry
checks, mapped pose measurements, fixed MMFF relaxation records and frozen
standardization weights. The output directory must be new.
The comparison includes all 18 output JSON files and the
`QUALIFIED_CHEMISTRY_PROTOCOL.json` definition record.

To rebuild the eight geometry checks from raw molecular coordinates and receptor
PDB files, use `analysis/rebuild_native_geometry.py --output DIRECTORY --workers 8`.
Extract `native_structures.zip`, `receptors_references_alignment.zip` and
`current_metrics.zip` first. It writes `GEOMETRY_RECORDS.json` and
`GEOMETRY_PROTOCOL.json`; supply the former to `structural.py --geometry-records`
for downstream statistics. The complete commands and source/target mapping are
in [the coordinate reconstruction guide](STRUCTURAL_AND_FIGURES.md#rebuild-native-geometry-from-coordinates).

The conformational cohort contains all 1,078 MolDuet/End-fusion qualified dual hit candidates:
710/71 for MolDuet and 269/28 for End-fusion on DP-M/DP-E. Coordinate-level functions,
mapping conventions and current inputs are documented in
[`STRUCTURAL_AND_FIGURES.md`](STRUCTURAL_AND_FIGURES.md).

## Fixed-parameter native relaxation

Aggregate the released per-side relaxation records:

```bash
python analysis/recompute_strain_original.py --output ../molduet-strain
```

To recalculate the MMFF94s energies from original native molecules, extract the
native structure asset and supply `--structures` explicitly:

```bash
python scripts/fetch_assets.py --asset native_structures.zip --extract
python analysis/recompute_strain_original.py \
  --structures results/structures/native \
  --missing-structures preserve-excluded \
  --output ../molduet-strain-energies --workers 16
```

`--structures` also accepts the downloaded `native_structures.zip`. The input
side selection defaults to `results/current/native/STRAIN_ROWS.json`; outputs
are `STRAIN_ROWS.json` and `STRAIN_SUMMARY.json` in a new directory. Relaxation
operates on molecule copies with one MMFF94s parameterization, hydrogen-only
minimization followed by all-atom local minimization. Endpoint admission
requires convergence, a nonnegative energy decrease and a complete supported
source/final label identity match.

With `--missing-structures preserve-excluded`, a side without an original binary
retains its recorded relaxation result only when reapplying the endpoint rule
excludes that side. These records remain in the population and coverage
denominator. Missing coordinates for an admitted side stop the calculation.
`RELAXATION_SOURCES.json` identifies each side's result source as
`original_coordinates` or `recorded_excluded_result`, and gives their counts.
The default `--missing-structures error` requires every original binary.

The single row-level admission field is `conditional_energy_proxy_admitted`.
The summary's `admitted` integer counts these included conformer sides.
`strain` stores the total MMFF94s local relaxation energy in kcal/mol;
`strain_per_heavy_atom` divides this value by `heavy_atoms` and is the reported
per-heavy-atom endpoint.

## Pose evaluation

[`evaluation/score_pose.py`](../evaluation/score_pose.py) exposes independent
native scoring, bounded local refinement and optional full Dock. Use its
`--help` and the packaged ligand/receptor coordinates, centres and seeds for
an individual evaluation. The molecular Dock preparation entry point is
[`evaluation/frozen_v3.py`](../evaluation/frozen_v3.py), with the environment
and usage described in [`docs/INSTALLATION.md`](../docs/INSTALLATION.md).

## LaMGen records and score-bound sensitivity

```bash
python scripts/fetch_assets.py --asset LaMGen_data.zip --extract
python baselines/lamgen/metrics.py --output ../lamgen-metrics
python baselines/lamgen/strain.py --analysis-dir analysis \
  --source-dir results/lamgen --output ../lamgen-strain --workers 8
python analysis/dock_sensitivity.py --output ../molduet-dock-sensitivity.json
```

The common affinity and chemical-space commands include LaMGen. Its molecular
properties use all chemically valid generated graphs. The MMFF94s local
relaxation-energy endpoint uses one generated free conformer per eligible attempt.
The common Dock acceptance
bound is +20 kcal/mol; the sensitivity command applies +10/+20/+50 uniformly
to every method while retaining failures in the applicable dual hit denominators.

Model and benchmark terminology and stable data identifiers are listed in
[nomenclature](../docs/NOMENCLATURE.md).
