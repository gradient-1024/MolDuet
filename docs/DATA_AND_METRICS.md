# Data and metric dictionary

## Benchmarks and evaluation populations

DP-M (DualPocket-Modelled) contains 100 target pairs and 20 generation attempts per pair;
DP-E (DualPocket-Experimental) contains ten experimentally grounded target pairs and 32 attempts per pair.
The nine generative settings therefore contribute **20,880 attempts**.
The Graph-GA baseline contributes **320 selected DP-E outputs**,
giving 21,200 evaluation records in 19 method/panel groups.

`data/A100/pairs.json` and `data/R10/pairs.json` index input tensors and PDB/SDF
structures. Source accessions, experimental evidence and pair-construction rules
are retained with the benchmark inputs. Together, DP-M and DP-E form the
DualPocket benchmark. Display names and stable internal identifiers are listed
in [nomenclature](NOMENCLATURE.md).

Attempt IDs retain internal model keys: `Full` denotes **MolDuet** and
`LateFusion` denotes **End-fusion**; `N1`, `N2` and `N3` denote **Write-only**,
**Unadapted** and **No-pooling**, respectively. Pair and replicate indices are zero-based.
`results/attempts/*.jsonl` provides the current attempt-level records;
`results/current/affinity/attempts.json` supplies the analysis input.
Graph-GA chemistry records use `GraphGA`, while affinity records and displayed
method names use `Graph-GA`.

### Graph-GA search and final selection

Graph-GA is evaluated on DP-E. Each pair has a budget of 512 evaluated identities:
128 initial and at most 384 evolved candidates. The initial population is sampled
without replacement from `ZINC_first_1000.smi` with seed 40000000 and shared across
the ten pairs. Population size is 128, offspring size is 25, and mutation
probability is 0.01. Search minimizes

`J = max(E_A, E_B) + 10 * (1 - QED)`.

Initialization or scoring failures consume a slot; duplicate identities and
chemically invalid proposals are resolved before another scoring call. Selection
uses successfully scored evolved candidates whose canonical non-isomeric SMILES
are absent from the entire 1,000-molecule seed pool. Candidates are ordered by
ascending `J`, canonical isomeric SMILES, then evaluation index; the first 32 per
pair are selected. The released run contains 5,120 search evaluations, 3,839
selection-eligible evolved candidates and 320 final outputs. Final embedding and
Dock use seeds independent of search. The implementation and configuration are
under [`baselines/graph_ga/`](../baselines/graph_ga/).

## Chemical validity and affinity

[`data/BENCHMARK_POLICY.json`](../data/BENCHMARK_POLICY.json) is the machine-readable
authority for panel sizes, evaluation populations and the two dual hit denominators.
The summary and bootstrap entry points validate their input grids against this
policy. `analysis/benchmark_policy.py` also checks its Release identifier against
`release_assets.json`.

The paper's chemically valid evaluation cohort comprises RDKit-sanitizable,
connected, radical-free graphs with the requested atom count and finite generated
coordinates where applicable. Paired-native outputs also require compatible
constitutional graphs. The released `chemical_valid` flags define this cohort.
The decoder-level `assess_molecule` helper checks sanitization and a nonempty
connected graph; method-specific tensor shapes, coordinates and native-output
checks are handled by the decoding and evaluation entry points.
Graph-GA validity applies to the retained molecular identity and final preparation.
LaMGen chemical validity uses the generated SMILES graph, including valid graphs
whose free-conformer reconstruction fails; atom count follows the generated
identity. Its free conformer uses the official torsion order and seeded embedding.
Stereochemical completeness is assessed by the paired-native endpoints below;
chemical validity and ordinary Dock admit partially specified identities.

| Endpoint | Definition and population |
| --- | --- |
| Validity | Chemically valid attempts divided by all scheduled attempts; Graph-GA uses its planned final evaluation slots. |
| Raw-pose MaxVina | `max(E_A, E_B)` from independent Vina scoring of the two unchanged native inputs. |
| Bounded-local MaxVina | `max(E_A, E_B)` after up to 20 successive local updates, each retaining a score decrease greater than 0.0005 kcal/mol and heavy-atom displacement within 1 Å RMSD and 2 Å maximum displacement from the original pose. |
| Dock MaxVina | `max(E_A, E_B)` from independent full Dock searches; each side contributes its lowest signed score. Units are kcal/mol; lower is favourable. |
| dual hit | Both accepted candidate Dock scores are strictly lower than their respective reference scores: `E_A < R_A` and `E_B < R_B`. |
| hit rate per attempt | `100 * H / N`, where `H` is the dual hit count and `N` is 2,000 DP-M or 320 DP-E scheduled generation attempts. |
| hit rate per valid molecule | `100 * H / N_V`, where `N_V` contains all chemically valid attempts, including those with unsuccessful Dock. |

The two dual hit percentages share the same numerator and retain repeated identities.
Graph-GA uses `N = 320` planned final evaluation slots and chemically valid selected
outputs for `N_V`; its search budget is recorded separately. Both target-specific
references are available for every pair in both panels.

Each scoring stage uses its own finite dual-score population for its mean, median
and count. Dock additionally requires MaxVina ≤ +20 kcal/mol; raw and bounded-local
pose scores use their defined independent populations. The two dual hit denominators
retain Dock failures. Raw Dock scores are retained, and +10/+50 kcal/mol sensitivity
results are provided in `results/current/affinity/threshold_sensitivity.json`. The
non-positive subsets in Supplementary Table 4b and the histogram display range
are identified separately. Raw, bounded-local and Dock computations are independent.

MolDuet, FuseDiff, Write-only, No-pooling and End-fusion supply their generated A/B conformers to their
respective receptors. DualDiff and SimpleFusion supply their single internal
conformer in the two saved receptor frames. Unadapted supplies the same generated
single-pocket conformer to both receptor searches. These eight settings retain
their decoded heavy-atom coordinates through hydrogen addition and PDBQT
preparation. Graph-GA final evaluation uses ETKDGv3 embedding and MMFF94s
preparation of its selected identity. LaMGen uses its generated free conformer for both independent Dock searches.
The per-method
[Dock input routes](DOCK_ROUTES.md) specify decoding, stereo provenance,
coordinate handling, preparation and seed locations. The common Dock configuration is a receptor-centred 20 Å cube,
AutoDock Vina 1.2.7, exhaustiveness 8, nine poses and one CPU per call. LaMGen ligands use SDF → OpenBabel MOL2 → AutoDockTools PDBQT with
`-A hydrogens`; the other methods use Meeko 0.5.1 with rigid macrocycles. Receptor centres and per-side
seeds are retained in the evaluation data.

## Native stereochemical evidence

Paired-native endpoints apply to **MolDuet, FuseDiff, Write-only, No-pooling and End-fusion**, which
generate two pocket-specific conformations. They are `N/A` for DualDiff,
SimpleFusion, Unadapted, LaMGen and Graph-GA.

The evaluation uses copies of the original native molecules, RDKit 2024.03.4,
coordinate-derived labels and all complete constitutional atom mappings.
Mappings preserve element, formal charge, isotope, aromaticity, total hydrogen
count, radical count and every bond. Comparison requires complete enumeration
below the 1,048,576-match cap.

For chemically valid pairs with detected potential tetrahedral or E/Z features:

- **S, supported agreement:** complete matching canonical isomeric identities,
  local geometrical support for all assignments, and agreement between mapped
  label and coordinate comparisons.
- **D, supported conflict:** every complete constitutional mapping has at least
  one conflict supported by both labels and local coordinates.
- **U, unresolved:** the remaining potentially stereogenic pairs.

An unspecified label alone contributes unresolved evidence. A supported conflict
elsewhere can establish D. Pairs with no detected potential stereo units form a
separate class; a common complete identity qualifies when no unsupported feature
is present. Unsupported classes, including cumulated double-bond systems, are
tracked explicitly. An unsupported feature prevents S while allowing a supported
conflict in another unit to establish D.

Tetrahedral support requires each centre-relative three-neighbour determinant
to have absolute volume greater than 0.1 Å³ and the assigned orientation. With
four neighbours, determinants must alternate signs. E/Z support checks the
directions of every explicit substituent pair, the assigned label and that unit's
heavy-atom planarity. Primary results use unchanged coordinates (`geometry_0`).
The `geometry_0.001` and `geometry_0.01` analyses certify orientation signs for
per-atom displacement bounds of 0.001 and 0.01 Å, with labels and planarity fixed.
The full analytic tests are in
[`analysis/native_stereo.py`](../analysis/native_stereo.py).

S/D/U rates use chemically valid pairs with detected potential stereo as their
conditional denominator; all-attempt incidences are reported separately.
Complexity is the mapped union of supported units, minimizing the
`(total, tetrahedral, E/Z)` count vector across complete constitutional mappings.
Standardization crosses tetrahedral count 0/1/2/3/4+ with E/Z presence and fixes
pooled weights on the two methods' common strata. Its intervals condition on
both methods having observations in every positive-weight stratum in the same
resample. Separate percentile sensitivity envelopes assign absent-stratum rates
their full `[0, 1]` range.

## Geometry and joint qualification

The eight native geometry checks apply to unchanged coordinates:

| Check | Passing rule |
| --- | --- |
| G01: bond lengths | Bonded heavy-atom distances lie in `[0.75 L, 1.25 U]`. |
| G02: bond angles | Heavy-atom 1–3 distances lie in `[0.75 L, 1.25 U]`. |
| G03: internal clashes | Remaining heavy-atom distances are at least `0.70 L`. |
| G04: aromatic planarity | Matched five-/six-membered aromatic rings have maximum absolute distance to their least-squares plane ≤0.25 Å. |
| G05: double-bond planarity | Matched double-bond groups and every supported non-cumulated potential E/Z unit, including both endpoints and all adjacent heavy atoms, have maximum absolute plane distance ≤0.25 Å. |
| G06: receptor proximity | At least one ligand–receptor heavy-atom distance is ≤5 Å. |
| G07: receptor clash | For receptor atoms within 6 Å, distance divided by summed van der Waals radii is ≥0.75. |
| G08: receptor overlap | The 4.8 Å receptor neighbourhood has ShapeTverskyIndex ≤0.075, with `alpha=1`, `beta=0`, `vdwScale=0.8`, `ignoreHs=True`. |

G01–G03 use one preprocessing sequence: sanitize a copy, clear stereo tags,
reassign stereo from its original coordinates, clean/force assignment, and
sanitize again. RDKit bounds use `set15bounds=True`, `scaleVDW=True`,
`doTriangleSmoothing=True` and `useMacrocycle14config=False`. No atom or coordinate
is changed. `L` and `U` are the resulting lower and upper distance bounds.

Plane fits require enough distinct explicit heavy atoms and a unique fitted
normal; E/Z tests also require a substituent at each end and a nondegenerate
bond axis. An unassessable check is unavailable. Receptor selection retains
protein atoms and organic HETATM atoms with PDB residue metadata and uses the exclusions listed in
[`analysis/native_receptor_geometry.py`](../analysis/native_receptor_geometry.py). Validly empty receptor
neighbourhoods pass G07/G08; absent receptor proximity fails G06.
`analysis/rebuild_native_geometry.py` computes all eight checks directly from
the published native binary molecules and prepared receptor PDBs. The executable
protocol, input mapping and output fields are documented in the
[coordinate reconstruction guide](../analysis/STRUCTURAL_AND_FIGURES.md#rebuild-native-geometry-from-coordinates).

| Predicate | Same-attempt requirement after chemical validity |
| --- | --- |
| I | Supported common complete native identity: S, or an eligible common identity with no detected potential stereo. |
| G | All eight geometry checks assessable and passing on both native poses. |
| Q | I and G. |
| strict dual hit | I and dual hit. |
| J / JointHit | Q and dual hit. |
| qualified dual hit | Apply JointHit, then count distinct common complete identities within each target pair and sum across pairs. |

The strict dual hit rates per attempt and per valid molecule divide the same strict dual hit count by `N` and
`N_V`, respectively. JointHit yields likewise identify their denominator.
The deduplicated I/Q/J columns use `(target pair, common complete identity)`.
The G-only column uses `(target pair, ordered A identity, ordered B identity)`,
including partial or different recorded assignments. Each predicate is applied
before deduplication; flags from separate attempts are never combined.

## Molecular properties, chemical space and relaxation energy

Properties use every chemically valid source molecule, with branch A representing
paired-native outputs. QED, fragment/complexity SA, MW, logP, TPSA, heavy-atom
count and rotatable-bond count are attempt-weighted. Property qualification is
`MW ≤500`, `logP ≤5`, rotatable bonds `≤10` and SA `≤6`.

Constitutional keys retain connectivity, charges and isotopes while omitting
stereo annotations, with the recorded tautomer and protonation state unchanged.
Panel-wide deduplication selects the lowest attempt identifier. Scaffolds use
stereo-agnostic Bemis–Murcko frameworks and one `[ACYCLIC]` category. Qualified
scaffold statistics apply Q or J before deduplication and specify panel-wide or
scaffold–target-pair counting.

Morgan fingerprints use radius 2, 2,048 bits and `includeChirality=False`.
Primary internal diversity is `1 - sum(T_ij) / N_V²` over all ordered valid-attempt
pairs, including self-pairs and repeated identities. Distinct-identity diversity
uses the mean off-diagonal Tanimoto similarity over unique constitutional keys.
Training-set comparisons use 4,721 paired fine-tuning endpoint records and
their 4,638 distinct constitutional identities.

The native MMFF94s relaxation energy is the energy decrease from hydrogen-only
relaxation to all-atom local relaxation, divided by heavy-atom count. A single
MMFF parameterization is retained; admission requires both minimizations to
converge, a nonnegative decrease (numerical tolerance `1e-6` kcal/mol), and a
complete source/final label identity match within the supported stereo classes
(tetrahedral and non-cumulated E/Z). Coverage is reported over
all chemically valid native sides. See
[`analysis/native_strain.py`](../analysis/native_strain.py) and
[`analysis/README.md`](../analysis/README.md) for calculation and aggregation.

In `STRAIN_ROWS.json`, `conditional_energy_proxy_admitted` is the sole
per-conformer inclusion flag. `available` indicates that the energy calculation
returned finite values; it does not determine statistical inclusion.
`STRAIN_SUMMARY.json.admitted` is the count of rows whose
`conditional_energy_proxy_admitted` is true, grouped by method and dataset.

## Uncertainty and structural analyses

Confidence intervals use 20,000 whole-target-pair bootstrap draws, seed
20261017, with shared pair indices across methods and percentile 95% bounds.
Each resample retains the metric's numerator and denominator. Conditional
statistics use finite draws with a nonempty eligible population.

The conformational cohort contains all **1,078 MolDuet/End-fusion qualified dual hits**:
MolDuet DP-M/DP-E = 710/71 and End-fusion DP-M/DP-E = 269/28. Complete atom mappings,
symmetry handling, mapped dihedral changes, contacts and case selection are
specified in [`analysis/STRUCTURAL_AND_FIGURES.md`](../analysis/STRUCTURAL_AND_FIGURES.md).

## Molecular files and paths

Raw output tensors, vocabularies and decoders are described in
[`RAW_OUTPUTS.md`](RAW_OUTPUTS.md). `native_structures.zip` contains the original
serialized native RDKit objects; `current_molecule_structures.zip` contains
current decoded DualDiff objects and Graph-GA selected molecular identities.
Use the source paths in the current scientific records to select each object.

SDF archives use V3000 and nine-decimal coordinate precision. Their
`native_isomeric_smiles` and indexed non-tetrahedral metadata preserve full
source identity. Load them with the supplied reader:

```python
from pathlib import Path
from scripts.export_native_sdf import read_native_sdf

mol = read_native_sdf(
    Path("results/structures/native_sdf/Full__A100_p000_r000/side_0.sdf").read_bytes()
)
```

The reader restores indexed non-tetrahedral assignments when present and retains
the saved coordinates. Graph-GA's identity-only SDF entries provide 2D depictions;
its evaluated 3D poses are in the final Dock archive.

Stored file references use forward slashes relative to the **repository root**,
including references inside extracted JSON/CSV files. Examples:

- `data/A100/native_inputs/TEST_A001/input.pt`
- `data/R10/pairs/pair_00/input.pt`
- `data/evaluation_inputs/alignments/A100/pair_000.json`
- `results/structures/native/Full__A100_p000_r000/side_0.bin`

`#/record_id` identifies a JSON Pointer within the preceding file path. Asset
names, accessions, model versions and external URLs are identifiers. External
checkpoints are supplied by command-line arguments.

`data/PAIR_RECEPTOR_INDEX.json` maps pair indices to receptors and alignments.
Prepared receptors are under `data/evaluation_inputs/receptors/<ID>/` and
reference outcomes under `data/evaluation_inputs/references/<ID>/`. The 121
target-specific references provide finite scores for all DP-M/DP-E endpoints.
Alignment records contain transforms, anchor criteria, probe counts, scores,
seeds and the canonical frame. Preparation records retain molecular identity,
coordinate preservation and tool settings; stereo-completeness fields describe
the molecule and its eligibility for the relevant native endpoint.

Receptor command records identify the preparation recipe, including `pdb2pqr30`
and AutoDockTools `prepare_receptor4.py`. The distributed PDBQT files are the
evaluation inputs. `upstream_archive_member` identifies a member of the source
archive; its root-relative `path` identifies the distributed copy.
