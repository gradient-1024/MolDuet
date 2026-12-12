"""Smoke test the evaluation environment and the production PDBQT writer."""
import math
from pathlib import Path
import tempfile
import unittest

from rdkit import Chem
from rdkit.Chem import AllChem

from evaluation.local_scoring_helpers import pdbqt
from evaluation.pose_math import atoms as pdbqt_atoms


class PreparationTests(unittest.TestCase):
    def test_explicit_hydrogen_molecule_to_pdbqt(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)C(=O)O"))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=20261022), 0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "ligand.pdbqt"
            pdbqt(molecule, output)
            text = output.read_text()
        atoms = [line for line in text.splitlines()
                 if line.startswith(("ATOM  ", "HETATM"))]
        self.assertGreaterEqual(len(atoms), molecule.GetNumHeavyAtoms())
        self.assertIn("REMARK INDEX MAP", text)
        self.assertIn("ROOT", text)
        self.assertIn("TORSDOF", text)
        mapping = {}
        for line in text.splitlines():
            if line.startswith("REMARK INDEX MAP"):
                values = list(map(int, line.split()[3:]))
                self.assertEqual(len(values) % 2, 0)
                for original, serial in zip(values[::2], values[1::2]):
                    self.assertNotIn(original - 1, mapping)
                    mapping[original - 1] = serial
        parsed = pdbqt_atoms(text)
        coordinates = molecule.GetConformer().GetPositions()
        heavy = [atom.GetIdx() for atom in molecule.GetAtoms()
                 if atom.GetAtomicNum() > 1]
        self.assertEqual(len({mapping[index] for index in heavy}), len(heavy))
        for index in heavy:
            self.assertIn(index, mapping)
            self.assertIn(mapping[index], parsed)
            for measured, original in zip(parsed[mapping[index]]["xyz"], coordinates[index]):
                self.assertLessEqual(abs(measured - original), 0.000501)
        for line in atoms:
            for start, end in ((30, 38), (38, 46), (46, 54), (70, 76)):
                self.assertTrue(math.isfinite(float(line[start:end])))


if __name__ == "__main__":
    unittest.main()
