"""Export native RDKit structures as chemically faithful, indexed V3000 SDFs."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
from rdkit import Chem, rdBase


COORDINATE_DECIMALS = 9
COORDINATE_TOLERANCE = 5.1e-10
NON_TETRAHEDRAL_TAGS = {
    Chem.ChiralType.CHI_SQUAREPLANAR,
    Chem.ChiralType.CHI_TRIGONALBIPYRAMIDAL,
    Chem.ChiralType.CHI_OCTAHEDRAL,
}


def native_molecule(data):
    mol = Chem.Mol(data)
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol, confId=0, replaceExistingTags=True)
    return mol


def serialize_molecule(data, properties):
    mol = native_molecule(data)
    identity = Chem.MolToSmiles(mol, isomericSmiles=True)
    # MDL default valences can otherwise discard the original S/P hydrogen
    # counts. Store counts on the existing atoms; do not add hydrogen atoms.
    for atom in mol.GetAtoms():
        atom.SetNumExplicitHs(atom.GetTotalNumHs())
        atom.SetNoImplicit(True)
    mol.UpdatePropertyCache(strict=True)
    if Chem.MolToSmiles(mol, isomericSmiles=True) != identity:
        raise ValueError("Hydrogen-count encoding changed molecular identity")
    params = Chem.MolWriterParams()
    params.forceV3000 = True
    params.includeStereo = True
    params.kekulize = True
    params.precision = COORDINATE_DECIMALS
    block = Chem.MolToMolBlock(mol, params)
    fields = dict(properties, native_isomeric_smiles=identity)
    non_tetrahedral = [atom.GetIdx() for atom in mol.GetAtoms()
                       if atom.GetChiralTag() in NON_TETRAHEDRAL_TAGS]
    if non_tetrahedral:
        fields["native_non_tetrahedral_atoms"] = json.dumps(non_tetrahedral)
    fields = "".join(f">  <{key}>\n{value}\n\n" for key, value in fields.items())
    return (block + fields + "$$$$\n").encode("utf-8")


def read_native_sdf(record):
    """Read one exported SDF record (bytes), retaining non-tetrahedral stereo.

    RDKit's Mol reader does not fully assign non-tetrahedral stereochemistry.
    Only explicitly listed non-tetrahedral centers are perceived from the
    preserved 3D coordinates; tetrahedral and double-bond stereo are untouched.
    The resulting complete identity must match the saved native SMILES.
    """
    molecules = list(Chem.ForwardSDMolSupplier(
        BytesIO(record), sanitize=True, removeHs=False, strictParsing=True))
    if len(molecules) != 1 or molecules[0] is None:
        raise ValueError("SDF must contain one chemically valid molecule")
    parsed = molecules[0]
    if parsed.HasProp("native_non_tetrahedral_atoms"):
        indices = json.loads(parsed.GetProp("native_non_tetrahedral_atoms"))
        perceived = Chem.Mol(parsed)
        Chem.AssignStereochemistryFrom3D(perceived, confId=0, replaceExistingTags=True)
        for index in indices:
            atom = perceived.GetAtomWithIdx(index)
            if atom.GetChiralTag() not in NON_TETRAHEDRAL_TAGS:
                raise ValueError("Listed non-tetrahedral center cannot be recovered")
            target = parsed.GetAtomWithIdx(index)
            target.SetChiralTag(atom.GetChiralTag())
            target.SetIntProp("_chiralPermutation", atom.GetIntProp("_chiralPermutation"))
    if (not parsed.HasProp("native_isomeric_smiles") or
            Chem.MolToSmiles(parsed, isomericSmiles=True) != parsed.GetProp("native_isomeric_smiles")):
        raise ValueError("SDF does not reproduce its saved native stereochemical identity")
    return parsed


def validate_record(data, record, properties):
    source = native_molecule(data)
    parsed = read_native_sdf(record)
    atoms = lambda mol: [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(),
                          a.GetTotalNumHs(), a.GetNumRadicalElectrons())
                         for a in mol.GetAtoms()]
    bonds = lambda mol: sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                                max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                                b.GetBondTypeAsDouble()) for b in mol.GetBonds())
    if atoms(source) != atoms(parsed) or bonds(source) != bonds(parsed):
        raise ValueError("SDF changed indexed atoms, hydrogen counts or bonds")
    if Chem.MolToSmiles(source, isomericSmiles=True) != Chem.MolToSmiles(parsed, isomericSmiles=True):
        raise ValueError("SDF changed molecular or stereochemical identity")
    error = float(np.abs(source.GetConformer().GetPositions()
                         - parsed.GetConformer().GetPositions()).max())
    if error > COORDINATE_TOLERANCE:
        raise ValueError(f"Coordinate change exceeds writer precision: {error}")
    if any(not parsed.HasProp(k) or parsed.GetProp(k) != str(v)
           for k, v in properties.items()):
        raise ValueError("SDF changed sample metadata")
    return error


def export_archive(source, output):
    """Convert native_structures.zip without changing the source archive."""
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    counts = Counter()
    non_tetrahedral_count = 0
    names = set()
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(
            temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as dst:
        for name in src.namelist():
            if not name.endswith(".bin"):
                continue
            parts = PurePosixPath(name).parts
            if len(parts) != 3 or parts[0] != "native" or parts[2] not in {"side_0.bin", "side_1.bin"}:
                raise ValueError(f"Unexpected native structure path: {name}")
            ident = parts[1]
            model, sample = ident.split("__", 1)
            properties = dict(attempt_id=ident, dataset=sample.split("_", 1)[0],
                              model=model, native_side=parts[2][5],
                              coordinate_conversion="original coordinates rounded to 9 decimal places by V3000 writer")
            data = src.read(name)
            record = serialize_molecule(data, properties)
            non_tetrahedral_count += b">  <native_non_tetrahedral_atoms>" in record
            try:
                validate_record(data, record, properties)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
            target = f"native_sdf/{ident}/{parts[2][:-4]}.sdf"
            if target in names:
                raise ValueError(f"Duplicate structure: {target}")
            names.add(target)
            dst.writestr(target, record)
            counts[model] += 1
        conversion = dict(format="V3000", rdkit=rdBase.rdkitVersion,
                          coordinate_precision_decimal_places=COORDINATE_DECIMALS,
                          stereochemistry="assigned from original 3D coordinates",
                          hydrogen_counts="stored on existing atoms; no atoms added",
                          coordinates="original generated coordinates; no embedding or optimization",
                          identity_property="native_isomeric_smiles",
                          non_tetrahedral_stereochemistry={
                              "atom_index_property": "native_non_tetrahedral_atoms (zero-based)",
                              "encoding": "preserved 3D coordinates and native_isomeric_smiles",
                              "reader": "scripts.export_native_sdf.read_native_sdf",
                              "records": non_tetrahedral_count},
                          count=sum(counts.values()), per_model=dict(counts))
        dst.writestr("CONVERSION.json", json.dumps(conversion, indent=2) + "\n")
    temporary.replace(output)
    return conversion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Path to native_structures.zip")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output ZIP path")
    args = parser.parse_args()
    result = export_archive(args.input, args.output)
    print(f"Exported {result['count']} V3000 structures to {args.output}")


if __name__ == "__main__":
    main()
