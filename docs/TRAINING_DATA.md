# Paired training structures

Two Release assets provide the inputs to the published two-stage training
runners. Extract both with the download helper:

```bash
python scripts/fetch_assets.py --asset training_metadata.zip --extract
python scripts/fetch_assets.py --asset training_structures.zip --extract
python scripts/run_python.py scripts/check_training_data.py --decode-all
```

The resulting `data/training_metadata/` directory contains the five original
metadata files and `data.mdb`. Pass this directory as `--data` to the MolDuet, Write-only,
No-pooling and End-fusion training commands. An original, unadapted FLOWR.ROOT checkpoint is
still required as `--official`; the MolDuet final EMA backbone is not that
training initialization.

## Indexing and scientific scope

`records.jsonl` retains all 113,459 original endpoint records. The database
contains the 11,794 distinct endpoint structures referenced by the 12,779
training pairs and 206 clean validation pairs. The training endpoints number
11,382; the clean paired validation endpoints number 412. Both stages of the
published MolDuet/Write-only/No-pooling/End-fusion runners use these paired pools. Unadapted and SimpleFusion
do not train additional parameters and do not require this database.

LMDB keys are the original decimal endpoint indices, encoded as UTF-8. They
are deliberately **not renumbered**. The `indices` fields in the pair files
therefore address the same structures as during the original runs. Each
stored PocketComplex value is copied byte for byte from the original
prepared training database, retaining ligand atom order, chemical microstate,
pocket atoms and coordinates. No SDF conversion, re-embedding or chemical
standardization is performed during export.

This is a sparse database: `__len__` and the two original per-index length
arrays retain the 113,459-entry index domain, while `paired_indices` lists
the 11,794 keys actually supplied. Use the pair files or `paired_indices` to
enumerate available structures; iterating `range(len(dataset))` would include
unpublished single-only records. The original metadata are kept intact to
preserve split definitions and provenance. The unused single-only pool and
the full upstream pretraining corpus are outside this paired-training asset.

`check_training_data.py --decode-all` checks coverage of every required key,
decodes all supplied structures, checks endpoint IDs, atom counts, indexed
chemistry and stereochemical identities recovered from the saved coordinates,
compares both endpoints' indexed graphs for every training and clean validation
pair, and prepares actual training and validation minibatches. It prints its
result without writing a report. The same check can be run with each trainable
ablation's module paths:

```bash
python scripts/run_python.py --ablation Write-only scripts/check_training_data.py
python scripts/run_python.py --ablation No-pooling scripts/check_training_data.py
python scripts/run_python.py --ablation End-fusion scripts/check_training_data.py
```

These input checks do not perform an optimizer update or reproduce full training.

## Exporting from an existing prepared database

The released LMDB can be used directly. For a holder of the original prepared
database, the deterministic selection and byte-preserving export program is:

```bash
python data_preparation/export_training_structures.py \
  --source /path/to/original/prepared/data.mdb \
  --metadata data/training_metadata \
  --output /path/to/new/paired_lmdb
```

The output directory must be new. The exporter selects exactly the union of
training-pair and clean-validation endpoint indices and compares every copied
value with its source. It exports `data.mdb` plus LMDB's local lock file; only
`data.mdb` is needed for distribution and read-only loading.

## Source and access

The structures originate from FLOWR-prepared BindingNet High complexes.
Per-endpoint BindingNet v2, ChEMBL, UniProt and protein-structure identifiers,
modeled-pose status, pocket cutoff and preparation metadata are retained in
`records.jsonl`. Upstream download instructions are in
[`upstream/flowr_root/README.md`](../upstream/flowr_root/README.md#data).
The prepared subset is available to users with access to this repository's
Release. Redistribution and reuse of upstream materials remain subject
to the original sources' applicable terms; the subset does not grant a new
license over those materials. See [third-party notices](../THIRD_PARTY_NOTICES.md).
