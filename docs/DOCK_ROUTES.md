# Dock input routes

[`data/DOCK_ROUTES.json`](../data/DOCK_ROUTES.json) specifies protocol
`molduet_dock_input_routes_v1`. The paths resolve from the repository root after
extracting the assets selected by `release_assets.json`. `side` is 0 or 1, and
`attempt_id` is the identifier in the released attempt-level records.

| Method | Graph reconstruction | Coordinates supplied to the two searches | Embedding / pre-Dock force field |
| --- | --- | --- | --- |
| MolDuet | FLOWR.ROOT atom, charge and bond categories | Generated A/B conformers in their respective receptor frames | None / none |
| FuseDiff | Official atom-and-bond reconstruction | Generated A/B conformers in their respective receptor frames | None / none |
| Write-only | FLOWR.ROOT atom, charge and bond categories | Generated A/B conformers in their respective receptor frames | None / none |
| No-pooling | FLOWR.ROOT atom, charge and bond categories | Generated A/B conformers in their respective receptor frames | None / none |
| End-fusion | FLOWR.ROOT atom, charge and bond categories | Generated A/B conformers in their respective receptor frames | None / none |
| DualDiff | Official coordinate/atom-class reconstruction and V3 sanitization, including the official tetravalent-N charge rule | One internal conformer in the two saved receptor frames | None / none |
| SimpleFusion | FLOWR.ROOT atom, charge and bond categories | One internal conformer in the two saved receptor frames | None / none |
| Unadapted | FLOWR.ROOT atom, charge and bond categories | The same selected-source-pocket conformer for both receptors | None / none |
| LaMGen | Generated SMILES and torsions | One generated free conformer for both searches | Seeded EmbedMultipleConfs / none |
| Graph-GA (DP-E) | RDKit parsing of the selected identity | One prepared conformer translated to each receptor box centre | ETKDGv3 / MMFF94s, at most 200 iterations |

For MolDuet, FuseDiff, Write-only, Unadapted, No-pooling, End-fusion, DualDiff
and SimpleFusion, Dock preparation retains the recorded
reconstructed graph and stereochemical assignments. Hydrogen addition uses
`Chem.AddHs(..., addCoords=True)` and preserves decoded heavy-atom coordinates.
DualDiff and SimpleFusion use the saved rigid alignment to represent their
internal conformer in the two receptor frames. Unadapted's stored `side_0.bin` is its
single selected-source-pocket output; it is supplied to both independent searches.
The preparation/search implementation is
[`evaluation/frozen_v3.py`](../evaluation/frozen_v3.py).

Graph-GA retains specified stereo and applies its recorded seeded identity
assignment before selection and evaluation. Its final ETKDGv3 conformer uses a
separate embedding seed, followed by MMFF94s with `maxIters=200`; a nonnegative
minimizer status admits preparation. Each receptor receives a translated copy
of this conformer. The implementation is
[`frozen_docking.py`](../baselines/graph_ga/implementation/frozen_docking.py),
and the exact final embedding and Dock seeds are in
[`evaluation_manifest.json`](../baselines/graph_ga/inputs/evaluation_manifest.json).

LaMGen uses OpenBabel 3.1.0 SDF-to-MOL2 conversion and AutoDockTools
`prepare_ligand4.py -A hydrogens`; its SMILES/torsion reconstruction uses the
recorded generation seed. The other methods use Meeko 0.5.1 with
`rigid_macrocycles=True`. All methods use AutoDock Vina 1.2.7,
a receptor-centred 20 Å cube, exhaustiveness 8, nine requested poses and one CPU
per call. Each side contributes its lowest signed energy; accepted dual-Dock results have
MaxVina ≤ +20 kcal/mol. Both dual hit denominators retain score-domain failures. Stereo completeness,
native-pose scoring and bounded-local scoring are separate endpoints and are
not prerequisites for ordinary Dock.

The route JSON supplies the source-molecule, prepared SDF, PDBQT and per-side
`DOCKING.json` paths for each method. `DOCKING.json` retains the raw signed search score, actual seed, receptor and
search parameters. `results/attempts/*.jsonl` and
`results/current/affinity/attempts.json` provide the accepted endpoints, unfiltered
score fields and target-specific reference scores. The archived DualDiff-mode
`minimize` diagnostic uses unrestricted Vina optimization; the paper's bounded
local endpoint follows [`score_pose.py`](../evaluation/score_pose.py) independently.

Raw-pose and bounded-local scores measure the generated poses. Paired-native
identity/geometry endpoints apply to MolDuet, FuseDiff, Write-only, No-pooling and End-fusion; they are
`N/A` for the single-conformer and identity-only methods. Endpoint populations
and both dual hit denominators are defined in the [metric dictionary](DATA_AND_METRICS.md).
