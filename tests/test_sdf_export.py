"""Regression cases for stereo and hydrogen preservation in portable SDFs."""
from io import BytesIO
import math
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_native_sdf import (export_archive, native_molecule, read_native_sdf,
                               serialize_molecule, validate_record)


def structure(smiles, positions=None):
    mol = Chem.MolFromSmiles(smiles)
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.Set3D(True)
    for i in range(mol.GetNumAtoms()):
        xyz = positions[i] if positions else (
            1.4 * math.cos(i), 1.4 * math.sin(i), .123456789123 * i)
        conformer.SetAtomPosition(i, xyz)
    mol.AddConformer(conformer)
    return mol.ToBinary()


class SDFExport(unittest.TestCase):
    def test_coordinate_defined_double_bond_is_read_as_stereospecific(self):
        data = structure("FC=CF", [(-1, 1, 0), (0, 0, 0), (1, 0, 0), (2, -1, 0)])
        record = serialize_molecule(data, {"attempt_id": "Full__A100_p000_r000"})
        mol = next(Chem.ForwardSDMolSupplier(BytesIO(record)))
        self.assertEqual(Chem.MolToSmiles(mol), "F/C=C/F")
        validate_record(data, record, {"attempt_id": "Full__A100_p000_r000"})

    def test_aromatic_and_hypervalent_hydrogens_survive_standard_reading(self):
        for smiles in ["c1cc[nH]c1", "C[SH2]C", "O[PH2](O)O"]:
            with self.subTest(smiles=smiles):
                data = structure(smiles)
                record = serialize_molecule(data, {})
                mol = next(Chem.ForwardSDMolSupplier(BytesIO(record)))
                self.assertEqual(Chem.MolToSmiles(mol, isomericSmiles=False),
                                 Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False))
                validate_record(data, record, {})

    def test_archive_retains_sample_names_properties_and_original_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "native.zip", root / "sdf.zip"
            data = structure("FC(Cl)(Br)I", [(-1, 1, 1), (0, 0, 0),
                                            (1, -1, 1), (1, 1, -1), (-1, -1, -1)])
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("native/N3__R10_p002_r031/side_1.bin", data)
            original = source.read_bytes()
            result = export_archive(source, target)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(result["per_model"], {"N3": 1})
            with zipfile.ZipFile(target) as archive:
                record = archive.read("native_sdf/N3__R10_p002_r031/side_1.sdf")
            mol = next(Chem.ForwardSDMolSupplier(BytesIO(record)))
            self.assertEqual(mol.GetProp("attempt_id"), "N3__R10_p002_r031")
            self.assertEqual(mol.GetProp("dataset"), "R10")
            self.assertEqual(mol.GetProp("native_side"), "1")
            self.assertEqual(mol.GetNumAtoms(), 5)
            validate_record(data, record, {"model": "N3"})

    def test_non_tetrahedral_center_retains_explicit_identity(self):
        data = structure("FP(Cl)(Br)(I)O", [(1, 0, 0), (0, 0, 0),
                         (-.5, .866, 0), (-.5, -.866, 0), (0, 0, 1), (0, 0, -1)])
        expected = Chem.MolToSmiles(native_molecule(data), isomericSmiles=True)
        self.assertIn("@TB", expected)
        record = serialize_molecule(data, {})
        ordinary = next(Chem.ForwardSDMolSupplier(BytesIO(record), removeHs=False))
        self.assertEqual(ordinary.GetProp("native_isomeric_smiles"), expected)
        self.assertEqual(ordinary.GetProp("native_non_tetrahedral_atoms"), "[1]")
        self.assertEqual(Chem.MolToSmiles(read_native_sdf(record)), expected)
        validate_record(data, record, {})

    def test_reader_rejects_identity_mismatch(self):
        data = structure("FC=CF", [(-1, 1, 0), (0, 0, 0), (1, 0, 0), (2, -1, 0)])
        record = serialize_molecule(data, {}).replace(b"F/C=C/F", b"F/C=C\\F")
        with self.assertRaisesRegex(ValueError, "saved native stereochemical identity"):
            read_native_sdf(record)


if __name__ == "__main__":
    unittest.main()
