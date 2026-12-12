"""Copy the exact PocketComplex bytes needed by paired training and validation.

This exports a sparse, original-index LMDB from an existing prepared database.
It never reconstructs molecules, renumbers atoms or changes protonation states.
The published training_structures.zip supplies this result directly.
"""
import argparse
import json
from pathlib import Path
import pickle

import lmdb


METADATA_KEYS = (b"__len__", b"lengths_no_pocket_hs", b"lengths_no_ligand_pocket_hs")


def required_indices(metadata):
    root = Path(metadata)
    indices = set()
    counts = {}
    for name, split in (("pairs.jsonl", "train"),
                        ("pairs_val_pretraining_clean.jsonl", "val")):
        count = 0
        with (root / name).open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["split"] == split:
                    indices.update(map(int, row["indices"]))
                    count += 1
        counts[split] = count
    if not indices:
        raise ValueError("No paired training/validation endpoints in the metadata")
    return sorted(indices), counts


def export(source, metadata, output):
    source, output = Path(source), Path(output)
    indices, counts = required_indices(metadata)
    # A fresh directory prevents an export from altering another database.
    output.mkdir(parents=True, exist_ok=False)
    source_env = lmdb.open(str(source), subdir=source.is_dir(), readonly=True,
                           lock=False, readahead=False, create=False)
    try:
        with source_env.begin() as txn:
            values = {key: txn.get(key) for key in METADATA_KEYS}
            if any(value is None for value in values.values()):
                raise ValueError("The source lacks PocketComplex LMDB metadata")
            original_length = int(pickle.loads(values[b"__len__"]))
            if max(indices) >= original_length:
                raise ValueError("Pair indices exceed the source database index range")
            size = sum(len(value) for value in values.values())
            for index in indices:
                value = txn.get(str(index).encode())
                if value is None:
                    raise KeyError(f"Source LMDB has no original endpoint index {index}")
                size += len(value)
            target_env = lmdb.open(str(output), map_size=size * 2 + 128 * 1024**2)
            try:
                with target_env.begin(write=True) as target:
                    for key, value in values.items():
                        target.put(key, value)
                    target.put(b"paired_indices", pickle.dumps(indices, protocol=4))
                    for index in indices:
                        key = str(index).encode()
                        target.put(key, txn.get(key))
                target_env.sync()
                with target_env.begin() as target:
                    for key, value in values.items():
                        if target.get(key) != value:
                            raise ValueError(f"LMDB metadata changed during export: {key!r}")
                    for index in indices:
                        key = str(index).encode()
                        if target.get(key) != txn.get(key):
                            raise ValueError(f"PocketComplex bytes changed at index {index}")
            finally:
                target_env.close()
    finally:
        source_env.close()
    return {"original_index_count": original_length,
            "available_endpoints": len(indices), "pairs": counts,
            "preserved": "original keys and PocketComplex bytes"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path,
                        help="Original prepared LMDB directory or data.mdb file")
    parser.add_argument("--metadata", required=True, type=Path,
                        help="Directory containing the published paired metadata")
    parser.add_argument("--output", required=True, type=Path,
                        help="New directory for the subset LMDB")
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.metadata, args.output), indent=2))


if __name__ == "__main__":
    main()
