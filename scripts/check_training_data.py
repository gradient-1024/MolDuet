"""Validate released paired structures and build real training/validation batches.

Run through scripts/run_python.py in the generation environment. Results are
printed only; this command creates no audit files or optimizer checkpoints.
"""
import argparse
import json
from pathlib import Path
import pickle

import torch
from rdkit import Chem

from data_preparation.export_training_structures import required_indices
from dualflow.data import Pools, Records, planned_rows
from molduet_ablation.data import AblationCollate
from flowr.data.dataset import PocketComplexLMDBDataset
from flowr.util.rdkit import IDX_BOND_MAP


def finite_tensors(value):
    if isinstance(value, torch.Tensor):
        if not bool(torch.isfinite(value).all()):
            raise ValueError("A prepared training tensor contains non-finite values")
    elif isinstance(value, dict):
        for item in value.values():
            finite_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite_tensors(item)


def indexed_bonds(molecule):
    """Compare bond chemistry in fixed atom order after aromatic perception."""
    return sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                   max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), str(b.GetBondType()))
                  for b in molecule.GetBonds())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/training_metadata"))
    parser.add_argument("--decode-all", action="store_true",
                        help="Decode every required endpoint and compare paired indexed graphs")
    parser.add_argument("--batch-pairs", type=int, default=2)
    args = parser.parse_args()
    if args.batch_pairs < 1:
        parser.error("--batch-pairs must be positive")
    torch.set_num_threads(1)
    indices, pair_counts = required_indices(args.data)
    if not (args.data / "data.mdb").is_file():
        raise FileNotFoundError("Extract training_structures.zip beside the training metadata")
    native = PocketComplexLMDBDataset(args.data, remove_hs=True, remove_aromaticity=True)
    try:
        with native.env.begin() as txn:
            available = {int(key) for key, _ in txn.cursor() if key.isdigit()}
            missing = set(indices) - available
            if missing:
                raise ValueError(f"Missing {len(missing)} paired endpoint keys; first: {sorted(missing)[:8]}")
            declaration = txn.get(b"paired_indices")
            if declaration is not None and set(pickle.loads(declaration)) != available:
                raise ValueError("The sparse LMDB key declaration differs from its actual keys")
        decoded = 0
        if args.decode_all:
            needed = set(indices)
            with (args.data / "records.jsonl").open(encoding="utf-8") as handle:
                metadata = {row["index"]: row for row in map(json.loads, handle)
                            if row["index"] in needed}
            graphs = {}
            bond_codes = {str(bond): index for index, bond in IDX_BOND_MAP.items()}
            for index in indices:
                record = metadata[index]
                item = native[index]
                if item.system_id != record["system_id"]:
                    raise ValueError(f"Endpoint system_id differs at index {index}")
                ligand = item.ligand
                elements = tuple(map(int, ligand.atomics.tolist()))
                charges = tuple(map(int, ligand.charges.tolist()))
                if elements != tuple(record["graph_elements"]) or charges != tuple(record["graph_charges"]):
                    raise ValueError(f"Indexed ligand chemistry differs at index {index}")
                if len(ligand) != record["atoms"] or len(item.holo) != record["pocket_atoms"]:
                    raise ValueError(f"Ligand/pocket atom counts differ at index {index}")
                reference = Chem.RWMol()
                for element, charge in zip(elements, charges):
                    atom = Chem.Atom(element)
                    atom.SetFormalCharge(charge)
                    reference.AddAtom(atom)
                for left, right, kind in record["graph_bonds"]:
                    reference.AddBond(left, right, IDX_BOND_MAP[bond_codes[kind]])
                Chem.SanitizeMol(reference)
                finite_tensors([ligand.coords, torch.as_tensor(item.holo.atoms.coord)])
                molecule = ligand.to_rdkit()
                Chem.SanitizeMol(molecule)
                # The loader may choose another valid Kekule assignment for an
                # aromatic system. Compare aromatic-normalized bond chemistry
                # to the metadata; paired target tensors are compared exactly below.
                if indexed_bonds(molecule) != indexed_bonds(reference):
                    raise ValueError(f"Indexed ligand bonds differ at index {index}")
                # Training targets encode stereochemistry through their saved
                # coordinates, as in the original preparation procedure.
                Chem.AssignStereochemistryFrom3D(molecule, replaceExistingTags=True)
                Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
                if Chem.MolToSmiles(molecule, isomericSmiles=True) != record["canonical_isomeric_smiles"]:
                    raise ValueError(f"Prepared stereochemical identity differs at index {index}")
                graphs[index] = (elements, charges,
                                 tuple(map(tuple, ligand.adjacency.tolist())))
                decoded += 1
            for name, split in (("pairs.jsonl", "train"),
                                ("pairs_val_pretraining_clean.jsonl", "val")):
                with (args.data / name).open(encoding="utf-8") as handle:
                    for row in map(json.loads, handle):
                        if row["split"] == split:
                            left, right = row["indices"]
                            if graphs[left] != graphs[right]:
                                raise ValueError(f"Paired indexed graphs differ: {row['record_id']}")
    finally:
        native._close_env()
    batches = []
    for split in ("train", "val"):
        pools = Pools(args.data, split, clean=True)
        records = Records(pools)
        if args.batch_pairs > len(pools.groups["pair"]):
            raise ValueError("The batch size exceeds the number of distinct paired identities")
        selected = planned_rows(pools, "pair", 0, 17, args.batch_pairs)
        try:
            items = [records[("pair", index, 17001, 0)] for index in selected]
            batch = AblationCollate("F", training=(split == "train"))(items)
            finite_tensors(batch)
            batches.append({"split": split, "pairs": batch["pair_count"],
                            "endpoints": batch["endpoint_count"],
                            "records": batch["records"]})
        finally:
            if records.native is not None:
                records.native._close_env()
    print(json.dumps({"original_index_count": len(native),
                      "available_endpoints": len(available),
                      "required_endpoints": len(indices), "pairs": pair_counts,
                      "decoded_endpoints": decoded, "batches": batches}, indent=2))


if __name__ == "__main__":
    main()
