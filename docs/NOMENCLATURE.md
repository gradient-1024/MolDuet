# Paper names and data identifiers

The DualPocket benchmark comprises DP-M (DualPocket-Modelled) and DP-E
(DualPocket-Experimental). Tables, figures, summaries and explanatory text use
the names below. Internal identifiers define data joins, file paths, checkpoint
interfaces and sampling conditions.

| Paper name | Internal identifier |
|---|---|
| DP-M (DualPocket-Modelled) | `A100` |
| DP-E (DualPocket-Experimental) | `R10` |
| MolDuet | `Full` |
| Write-only | `N1` |
| Unadapted | `N2` |
| No-pooling | `N3` |
| End-fusion | `LateFusion`; directory `N4` |
| SimpleFusion | `SimpleFusion` |
| Graph-GA | `Graph-GA`; chemistry records `GraphGA` |

FuseDiff, DualDiff and LaMGen use their paper names as internal identifiers.
`molduet/naming.py` supplies the display names and command-line aliases. For
example, `--dataset DP-M` selects the `A100` records and produces the benchmark's
original condition IDs and request IDs. `--model End-fusion` resolves to
`LateFusion`; `scripts/run_python.py --ablation End-fusion` selects `ablations/N4/`.
The internal forms are also accepted.

| Paper metric | Result field | Meaning |
|---|---|---|
| dual hit | `DHA`, `DHA_hits` | Both accepted Dock scores strictly improve on their corresponding references. |
| hit rate per attempt | `DHA_all_percent`, `Attempt-DHA` | Dual hits divided by all scheduled attempts, expressed as a percentage. Graph-GA uses its planned final evaluation slots. |
| hit rate per valid molecule | `DHA_valid_percent`, `Valid-DHA` | The same dual hits divided by chemically valid attempts, including those with unsuccessful Dock. |
| strict dual hit | `StrictDHA` | Supported common native identity and dual hit in the same attempt. |
| qualified dual hit | `UniqueJointHit` | Identity- and geometry-qualified dual hits, deduplicated by complete common identity within each target pair. |
| MMFF94s local relaxation energy per heavy atom | `strain_per_heavy_atom` | The defined energy decrease from hydrogen-only to all-atom local relaxation, divided by `heavy_atoms` (kcal/mol per heavy atom). |

`strain` stores the total local relaxation energy, `native_energy - relaxed_energy`,
in kcal/mol. The per-heavy-atom metric is `strain_per_heavy_atom = strain / heavy_atoms`.

`JointHit` records qualification at the attempt level before deduplication;
`UniqueJointHit` records the corresponding distinct identities. Detailed
admission rules and denominators are in [data and metrics](DATA_AND_METRICS.md).
Numerical result fields, sample IDs, source accessions and random-seed
namespaces use their stable internal identifiers. NVIDIA A100 denotes GPU
hardware when used in a hardware specification.
