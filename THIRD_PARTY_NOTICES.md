# Third-party materials

- FLOWR.ROOT runtime source is included under its original MIT license:
  `upstream/flowr_root/LICENSE`. Its original README and dependency declarations
  are retained. This runtime is the required MolDuet backbone dependency.
- Packaged benchmark proteins, reference ligands and structural metadata retain
  their original PDB/UniProt/source identifiers and source metadata. Reuse of
  upstream materials remains subject to their applicable terms.
- The paired training LMDB is a subset of the original FLOWR-prepared BindingNet
  High complexes. Its original endpoint identifiers and preparation metadata
  accompany the structures; upstream source terms still apply. See
  `docs/TRAINING_DATA.md` for the subset's scope and access instructions.
- RDKit, AutoDock Vina, Meeko, PyTorch, and other libraries are dependencies;
  their licenses remain with their respective projects.
- The native DualDiff and FuseDiff reconstruction routines needed to decode the
  saved raw outputs are included in `third_party/raw_decoders/`, with their
  original notices and licenses. The Release assets contain their
  experimental outputs, raw tensors and evaluation configuration. Decoder roles
  and environments are described in
  [`third_party/raw_decoders/README.md`](third_party/raw_decoders/README.md).
- Graph-GA uses the DOCKSTRING graph crossover and mutation operators in
  `baselines/graph_ga/vendor/dockstring/src/graph_ga/`. Their MIT license and
  copyright notice are retained in
  [`baselines/graph_ga/vendor/dockstring/LICENSE`](baselines/graph_ga/vendor/dockstring/LICENSE).
  The accompanying GuacaMol MIT license is retained in
  [`baselines/graph_ga/vendor/guacamol/LICENSE`](baselines/graph_ga/vendor/guacamol/LICENSE).
- The Graph-GA initial pool is Jensen Group's `ZINC_first_1000.smi`, included
  under its MIT license in `baselines/graph_ga/vendor/jensen/`. See
  [`LICENSE`](baselines/graph_ga/vendor/jensen/LICENSE) and the
  [source file](https://github.com/jensengroup/GB_GA/blob/4b49f1822c5190e8b2bbb8b7403eed30af9e50fd/ZINC_first_1000.smi).
  The method reference is Jensen, J. H., *A graph-based genetic algorithm and
  generative model/Monte Carlo tree search for the exploration of chemical space*,
  Chemical Science 10, 3567–3572 (2019),
  [doi:10.1039/C8SC05372C](https://doi.org/10.1039/C8SC05372C).
- The Graph-GA synthetic accessibility implementation and fragment scores in
  `baselines/graph_ga/implementation/sa_score/` are the RDKit SA_Score material
  by Peter Ertl and Greg Landrum. Its Novartis BSD-style license is retained in
  [`LICENSE`](baselines/graph_ga/implementation/sa_score/LICENSE). The score is
  based on Ertl and Schuffenhauer, Journal of Cheminformatics 1, 8 (2009),
  [doi:10.1186/1758-2946-1-8](https://doi.org/10.1186/1758-2946-1-8).

Original MolDuet source code is distributed under the MIT License in `LICENSE`.
Model weights and datasets have separate terms.
Third-party materials retain the licenses and terms identified above.
See `docs/DATA_AVAILABILITY.md` for the distributed scientific materials.
