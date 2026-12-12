# Structural analysis

Run commands from the repository root using the Python 3.12 analysis environment
in `environment/analysis-requirements.txt`. The downloader selects each asset's
release tag from `release_assets.json`.

## Recompute structural statistics

```bash
python scripts/fetch_assets.py --asset current_metrics.zip --extract
python analysis/structural.py --output ../molduet-structural-results \
  --verify-against results/current/native
```

`structural.py` aggregates the released coordinate-derived evidence into the
paper's endpoint memberships, counts, distributions and bootstrap intervals.
Its inputs are `NATIVE_ROWS.json`, `GEOMETRY_RECORDS.json`, `POSE_ROWS.json`,
`STRAIN_ROWS.json` and `FROZEN_STRATA.json` under `results/current/native/`, plus
the chemistry rows under `results/current/chemistry/` and accepted/raw affinity
rows in `results/current/affinity/attempts.json`. The output directory must
be new. `--inputs DIRECTORY` selects another directory containing those native
inputs; `--root DIRECTORY` selects the repository/data root. Affinity defaults
to that root's current attempt file; `--affinity-rows FILE` explicitly selects
the matching affinity records when using other native inputs.

Native rows join current affinity by exact attempt ID, with matching method,
panel, pair, replicate and chemical validity. Cached `dual_Dock` and `MaxVina`
are refreshed using the common score domain. `raw_dual_Dock` and `raw_MaxVina`
retain the unfiltered finite-score evidence, and `score_upper_bound_kcal_mol`
records the bound. The existing native `raw_DHA` field means ordinary dual hit before
native identity/geometry qualification and is refreshed from affinity `DHA`.
Direct calls to `native_metrics.py` require `--affinity-rows` as well.

Inputs must be extracted before running the command.
`--analysis all`, `stereo` and `poses` all compute the connected endpoint set so
that qualification, pose cohorts and their summaries use the same predicates.
`--verify-against` checks all 18 output JSON files, including
`QUALIFIED_CHEMISTRY_PROTOCOL.json`, which records the property-screen and
qualification definitions used by the associated chemistry summaries.

## Rebuild native geometry from coordinates

```bash
python scripts/fetch_assets.py --asset native_structures.zip \
  --asset receptors_references_alignment.zip --asset current_metrics.zip --extract
python analysis/rebuild_native_geometry.py --workers 8 \
  --output ../molduet-native-geometry \
  --verify-against results/current/native/GEOMETRY_RECORDS.json
python analysis/structural.py \
  --geometry-records ../molduet-native-geometry/GEOMETRY_RECORDS.json \
  --output ../molduet-native-statistics --verify-against results/current/native
```

The rebuild command calculates G01–G08 from the original RDKit binaries and
prepared receptor PDB files. It writes `GEOMETRY_RECORDS.json` and
`GEOMETRY_PROTOCOL.json` to a new directory. The population comprises all 11,600
scheduled paired-native attempts from MolDuet, FuseDiff, Write-only, No-pooling and End-fusion;
18,590 conformers from the 9,295 chemically valid pairs are evaluated. Other
attempts retain an explicit unassessed state. Native side 0/1 corresponds to
the first/second receptor in `data/PAIR_RECEPTOR_INDEX.json`; this ordering,
attempt identity and chemical validity are checked against the affinity records.

Each side records the repository-relative molecular and receptor paths,
G01–G08 outcomes, distance-bound and plane evidence, receptor
selection counts, nearest receptor distance, clash witnesses and shape-overlap
value. Native coordinates remain in their input receptor frames. The receptor
parse, selection and numerical parameters are specified in
`GEOMETRY_PROTOCOL.json`. Statistical aggregation requires matching coordinate
evidence for G06–G08 as well as for the intramolecular checks.

`--root DIRECTORY` supplies another extracted data root. `--asset-dir DIRECTORY`
reads the three named ZIP assets directly; otherwise the command also searches
the release-specific `downloads/` locations. `--model MolDuet --dataset DP-E`
selects a complete method/panel for a smaller run. `--workers` controls CPU
processes. The command requires the analysis environment and no GPU.

## Coordinate-level definitions and implementations

| Module | Calculation |
| --- | --- |
| `native_stereo.py` | Coordinate-supported tetrahedral/E/Z S/D/U classifications under complete constitutional mappings, including displacement-bound analyses at 0, 0.001 and 0.01 Å. |
| `native_distance_geometry.py` | G01–G03 on uniformly preprocessed copies of original conformers using RDKit distance bounds. |
| `native_geometry.py` | Maximum absolute plane distances for aromatic groups, double-bond groups and each supported potential E/Z unit. |
| `native_receptor_geometry.py` | G06–G08: receptor selection, nearest distance, van der Waals clash witnesses and RDKit shape overlap in the native receptor frame. |
| `rebuild_native_geometry.py` | Validated attempt/receptor joins and complete G01–G08 records from molecular binaries and prepared receptor PDB files. |
| `native_torsion.py` | Complete stereo-preserving graph mappings, proper-rotation RMSD and mapped dihedral changes over all heavy-atom endpoint combinations. |
| `native_contacts.py` | Distance- and angle-qualified contact annotations for the illustrated cases. |
| `native_strain.py` | Fixed-parameter MMFF94s hydrogen-only and all-atom local relaxation. |
| `native_metrics.py`, `native_secondary_metrics.py` | Same-attempt endpoint admission, deduplication, cohort summaries, standardization and whole-pair intervals. |

The eight geometry checks are defined in
[`docs/DATA_AND_METRICS.md`](../docs/DATA_AND_METRICS.md) and Supplementary
Information, “Native-pose geometry checks”. G06–G08 use the receptor component
selection and proximity/overlap parameters recorded with the geometry evidence.

Native stereochemical classification covers 11,600 scheduled attempts across
MolDuet, FuseDiff, Write-only, No-pooling and End-fusion. Sanitization, connectivity and radical checks
establish chemical validity; supported common identity is a separate predicate.
S denotes complete common identity supported by local coordinates; D requires a
supported conflict under every complete mapping; the remaining potential-stereo
pairs are U. No-detected-potential and unsupported-feature classes are recorded
separately. The primary mode is `geometry_0`.

`GEOMETRY_RECORDS.json` stores native-conformer sources, the eight check outcomes,
and coordinate evidence. Its aggregate protocol is
`native_geometry_eight_checks_v1`; `geometry_source.checks` identifies G01–G08.
Each check is `true`, `false` or `null` for unassessable evidence. Planarity
evidence contains `matched_double_groups`, `matched_double_bond_flatness`,
per-unit `ez_units` and their combined `double_bond_flatness` outcome.
`NATIVE_ROWS.json` supplies identity and joint endpoint membership,
`STRAIN_ROWS.json` supplies energy measurements and eligibility, and
`POSE_ROWS.json` supplies the conformational cohort. The three stereo modes are
`geometry_0`, `geometry_0.001` and `geometry_0.01`, corresponding to the defined
coordinate displacement bounds in Å.

G01–G03 use RDKit 2024.03.4: sanitize, clear stereo tags, assign stereo from the
unchanged 3D coordinates, clean/force stereo assignment and sanitize again.
Distance bounds include 1–5 bounds, van der Waals scaling and triangle smoothing;
macrocycle 1–4 configuration is disabled. G04/G05 use a 0.25 Å maximum absolute
distance to the fitted plane, including a per-unit test for each supported
non-cumulated potential E/Z bond. Unassessable checks retain an unavailable state.

Stereo complexity uses the union of tetrahedral and E/Z units after a complete
constitutional mapping, minimizing the `(total, tetrahedral, E/Z)` count vector
over mappings. Standardization fixes pooled weights on common strata defined by
tetrahedral count 0/1/2/3/4+ and E/Z presence. Conditional intervals use resamples
with every positive-weight stratum observed in both compared methods. The
separately reported missing-stratum sensitivity envelope ranges absent-stratum
rates over `[0, 1]` before taking percentile bounds.

## Conformational cohort and atom correspondence

All **1,078 MolDuet/End-fusion qualified dual hit candidates** enter the structural cohort:

| Method | DP-M | DP-E |
| --- | ---: | ---: |
| MolDuet | 710 | 71 |
| End-fusion | 269 | 28 |

`results/current/native/POSE_ROWS.json` contains these measurements, indexed by
`id`, `model`, `dataset`, `pair` and `replicate`. Native structures are located
by attempt ID under `results/structures/native/`; final poses are under
`results/docking/`. Meeko `REMARK INDEX MAP` records identify the original heavy atoms in the
first Vina MODEL. Internal RMSD minimizes over translation, proper rotation and
complete stereo-preserving graph mappings. Receptor-frame RMSD permits the
mapping with coordinates fixed in the receptor frame. Mappings preserve
element, formal charge, isotope, aromaticity, total hydrogen count, radical
count and every bond; the molecular microstate is retained. Complete enumeration
is required below a 100,001-match limit.

For each bond matched by the frozen RDKit `Lipinski.RotatableBondSmarts`, every
pair of directly attached explicit heavy-atom neighbours contributes a dihedral.
Its change is the absolute wrapped angular difference in `[0°, 180°]`; the
per-bond value is the maximum over all endpoint combinations. A single complete
mapping applies to all bonds. Mappings within `1e-7` Å of the minimal proper-
rotation RMSD are resolved by the lexicographically smallest descending vector
of per-bond maxima. Each bond contributes once to the molecular mean; the
molecular maximum is the largest bond value. Remaining tied mappings give the
same scalar statistics. Input indices identify the displayed correspondence.

A molecule without eligible bonds or with an undefined required angle has an
unavailable dihedral statistic. Threshold rates such as `torsion_max > 30°` use
only dihedral-eligible candidates: 644/69 for MolDuet DP-M/DP-E and 249/27 for End-fusion.

| Field | Meaning |
| --- | --- |
| `id`, `model`, `dataset`, `pair`, `replicate` | Join keys to the attempt records and structures. |
| `*_internal` | Proper-rotation internal RMSD, in Å. |
| `native_dock_*_fixed` | Native-to-Dock receptor-frame RMSD, in Å. |
| `torsion_changes` | Per-bond atom indices, all endpoint combinations, mapped angles and angular changes. |
| `torsion_protocol`, `pose_mapping_protocol` | Named coordinate and mapping procedures. |
| `torsion_max`, `torsion_mean` | Maximum and mean per-bond mapped dihedral change, in degrees. |

Cross-pocket `*_AB_fixed` values retain the independent receptor frames;
cross-pocket conformational comparisons use `*_AB_internal`.

## Cases, contacts and statistical intervals

The DP-E illustration pool comprises the 19 MolDuet qualified dual hits retaining
both native poses within 2 Å of Dock in their receptor frames. The first case is
nearest the full 71-candidate DP-E median native A–B internal RMSD. The second
has the largest maximum mapped dihedral change among eligible candidates from
another pair; identifiers break ties. `CASE_SELECTION_CURRENT.json` records the
selection. The 109 reflection diagnostics are in `REFLECTION_PROBE.json`.

Contact annotations use unchanged heavy-atom coordinates. Ligand-donor
hydrogen bonds require donor–acceptor distance ≤3.5 Å, constructed H–acceptor
distance ≤2.6 Å and donor–H–acceptor angle ≥120°. Other eligible donor/acceptor
proximities within 3.5 Å are polar contacts. C···C distances ≤4 Å are labelled
carbon–carbon proximity. Receptor-donor contacts use the polar-distance category.

Structural medians, threshold fractions, qualified dual hit contrasts and Spearman
correlations use 20,000 whole-pair bootstrap draws, seed 20261017. Every qualifying
candidate from a sampled pair is retained. These follow the same pair-resampling
scheme as the primary affinity analysis in `bootstrap.py`.
