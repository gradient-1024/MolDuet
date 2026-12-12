"""CPU fixtures for identity fixing and exact evaluation semantics; no Dock calls."""
import copy
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import scoring_adapter as score

MANIFEST = Path(__file__).resolve().parent.parent / "inputs/evaluation_manifest.json"


def record(smiles="CCCO", pair=0, oracle=0, proposal=0):
    identity = score.prepare_identity(smiles)
    assert identity["status"] == "prepared", identity
    return dict(identity, smiles=smiles, pair_index=pair, oracle_index=oracle,
                candidate_index=proposal, proposal_index=proposal,
                candidate_id=f"GraphGA__R10_p{pair:03d}_q{proposal:06d}", origin="evolved")


class IdentityTests(unittest.TestCase):
    def test_unassigned_atom_and_bond_stereo_fixed_once_without_rng_mutation(self):
        before = random.getstate()
        first = score.prepare_identity("CC(F)C=CC")
        second = score.prepare_identity("CC(F)C=CC")
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "prepared")
        self.assertEqual(first["fixed_variants"], 1)
        self.assertEqual(random.getstate(), before)
        from rdkit import Chem
        mol = Chem.MolFromSmiles(first["canonical_isomeric_smiles"])
        self.assertTrue(all(str(s.specified) == "Specified" for s in Chem.FindPotentialStereo(mol)))

    def test_preserves_specified_stereo_and_removes_atom_map_labels(self):
        a = score.prepare_identity("C[C@H](F)CC")
        b = score.prepare_identity("[CH3:12][C@H:4](F)CC")
        self.assertEqual(a["canonical_isomeric_smiles"], b["canonical_isomeric_smiles"])
        self.assertEqual(a["identity_seed"], b["identity_seed"])
        self.assertIn("@", a["canonical_isomeric_smiles"])

    def test_wrong_identity_seed_cannot_search_another_isomer(self):
        first = score.prepare_identity("CC(F)CC")
        bad = score.prepare_identity("CC(F)CC", first["identity_seed"] + 1)
        self.assertEqual(bad["status"], "invalid")

    def test_invalid_and_disconnected_graphs_rejected(self):
        self.assertEqual(score.prepare_identity("not_smiles")["status"], "invalid")
        self.assertEqual(score.prepare_identity("CCO.[Na+]")["status"], "invalid")

    def test_imine_enumeration_failure_retains_partial_identity_and_specified_center(self):
        from rdkit import Chem
        smiles = "C[C@H](F)C(=N)C"
        before = random.getstate()
        result = score.prepare_identity(smiles)
        repeated = score.prepare_identity(smiles)
        self.assertEqual(result, repeated)
        self.assertEqual(random.getstate(), before)
        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["stereo_assignment_status"], "partial_preserved")
        self.assertFalse(result["stereo_complete"])
        self.assertTrue(result["enumeration_error"])
        self.assertEqual(result["fixed_variants"], 1)
        self.assertEqual(result["canonical_isomeric_smiles"], Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True))
        self.assertIn("@", result["canonical_isomeric_smiles"])

    def test_unresolved_cumulene_is_not_chemical_invalidity(self):
        from rdkit import Chem
        smiles = "CC=C=C(C)F"
        result = score.prepare_identity(smiles)
        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["stereo_assignment_status"], "partial_preserved")
        self.assertFalse(result["stereo_complete"])
        self.assertEqual(result["canonical_isomeric_smiles"], Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True))

    def test_initializer_accepts_partial_input_and_records_3d_identity_change(self):
        with tempfile.TemporaryDirectory() as directory:
            result = score.dock.initialize("CC(F)CCC", 41000000, directory)
            self.assertTrue(result["success"], result)
            self.assertFalse(result["input_stereo_complete"])
            self.assertFalse(result["stereo_identity_matches_request"])
            self.assertTrue(Path(directory, "standardized.bin").exists())

    def test_stereo_diagnostic_failure_does_not_reject_an_embedded_molecule(self):
        from rdkit import Chem
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(Chem, "AssignStereochemistryFrom3D", side_effect=ValueError("diagnostic fixture")):
                result = score.dock.initialize("CCCO", 41000000, directory)
            self.assertTrue(result["success"], result)
            self.assertIn("diagnostic fixture", result["stereo_diagnostic_error"])
            self.assertIsNone(result["stereo_identity_matches_request"])


class EnvironmentTests(unittest.TestCase):
    def test_pinned_runtime_loads_bundled_sa_fragment_table(self):
        from sa_score import sascorer
        with patch.object(sascorer, "readFragmentScores", wraps=sascorer.readFragmentScores) as load:
            versions = score.dock.check_environment()
        load.assert_called_once_with()
        self.assertEqual(versions, {"rdkit": "2024.03.4", "numpy": "1.26.4",
                                    "meeko": "0.5.1", "vina": "1.2.7"})

    def test_dependency_version_guard_remains_required(self):
        version = score.dock.importlib.metadata.version
        with patch.object(score.dock.importlib.metadata, "version",
                          side_effect=lambda name: "0.0" if name == "vina" else version(name)):
            with self.assertRaisesRegex(RuntimeError, "environment differs"):
                score.dock.check_environment()

    def test_unreadable_sa_table_is_an_environment_failure(self):
        from sa_score import sascorer
        with patch.object(sascorer, "readFragmentScores", side_effect=OSError("unreadable fragment table")):
            with self.assertRaisesRegex(OSError, "unreadable fragment table"):
                score.dock.check_environment()


class FinalPolicyTests(unittest.TestCase):
    def test_shared_boundary_and_unsuccessful_side_scores(self):
        cases = [
            (20.0, True, True, True),
            (21.0, True, True, False),
            (float("inf"), True, False, False),
            (float("nan"), True, False, False),
            (-9.0, False, False, False),
        ]
        for value, success, raw, accepted in cases:
            with self.subTest(value=value, success=success):
                row = dict(phase="final", molecular_valid=True, reference_complete=True,
                           DHA=True, status="scored", failure_stage=None, objective=0.0,
                           sides=[dict(success=success, vina_dock_raw=value),
                                  dict(success=True, vina_dock_raw=-8.0)])
                result = score.apply_final_score_policy(row)
                self.assertEqual(result["raw_dual_Dock"], raw)
                self.assertEqual(result["dual_Dock"], accepted)
                self.assertEqual(result["DHA"], accepted)
                self.assertEqual(result["raw_MaxVina"], max(value, -8.0) if raw else None)
                self.assertEqual(result["MaxVina"], max(value, -8.0) if accepted else None)
                self.assertEqual(result["score_upper_bound_kcal_mol"], 20.0)
                if raw and not accepted:
                    self.assertEqual(result["failure_stage"], "score_above_upper_bound")
                    self.assertIsNone(result["objective"])
                self.assertNotIn("raw_MaxVina", row)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name)
        # These CPU fixtures exercise scoring semantics without downloaded receptors.
        original_load = score.load_frozen_manifest
        self.manifest_loader = patch.object(score, "load_frozen_manifest", side_effect=lambda p: original_load(p, check_files=False))
        self.manifest_loader.start()
        self.scorer = score.DualTargetScorer(MANIFEST, self.output, check_runtime=False)
        self.env = patch.dict(os.environ)
        self.env.start()
        os.environ.pop("SLURM_JOB_ID", None)
        os.environ.pop("MOLDUET_REQUIRE_SLURM", None)

    def tearDown(self):
        self.manifest_loader.stop()
        self.env.stop()
        self.scorer.close()
        self.temp.cleanup()

    def selection_fixture(self, selected=None):
        from rdkit import Chem
        source = Path(__file__).resolve().parent.parent / "vendor/jensen/ZINC_first_1000.smi"
        entries = []
        for index, line in enumerate(source.read_text().splitlines()):
            mol = Chem.MolFromSmiles(line)
            entries.append(dict(pool_index=index, smiles=line, status="prepared",
                                canonical_connectivity=Chem.MolToSmiles(mol, isomericSmiles=False)))
        pool_path = self.output / "initial_pool.json"
        score.dock.dump(pool_path, dict(schema_version=1, entries=entries,
                        source=dict(path=str(source), sha256=score.digest(source))))
        selection = dict(schema_version=1, model="Graph-GA", initial_pool_manifest_path="initial_pool.json",
                         initial_pool_manifest_sha256=score.digest(pool_path), pairs=[
                             dict(pair_index=p, pair_id=self.scorer.tasks[p, 0]["pair_id"],
                                  candidates=[selected] if p == 0 and selected else []) for p in range(10)])
        path = self.output / "selection.json"
        score.dock.dump(path, selection)
        return path

    def test_selection_freezes_missing_slots_without_replacement(self):
        path = self.selection_fixture()
        _, slots = score.selection_slots(MANIFEST, path)
        self.assertEqual(len(slots), 320)
        self.assertTrue(all(s["candidate"] is None for s in slots))

    def test_complete_initial_library_is_excluded_even_with_false_novelty_flag(self):
        source = Path(__file__).resolve().parent.parent / "vendor/jensen/ZINC_first_1000.smi"
        candidate = record(source.read_text().splitlines()[0])
        candidate.update(initial_pool_member=False, slot_index=0)
        path = self.selection_fixture(candidate)
        with self.assertRaisesRegex(AssertionError, "original 1000-member library"):
            score.selection_slots(MANIFEST, path)

    def test_evolved_candidate_final_selection_binds_verified_search_receipt(self):
        candidate = record()
        with patch.object(score.dock, "molecular_side", return_value=dict(success=True, vina_dock_raw=-7.0)):
            result = self.scorer.score(candidate)
        candidate.update(initial_pool_member=False, slot_index=0,
                         search_receipt_path=result["receipt_path"], search_receipt_sha256=result["receipt_sha256"])
        path = self.selection_fixture(candidate)
        _, slots = score.selection_slots(MANIFEST, path)
        self.assertEqual(slots[0]["candidate"]["candidate_id"], candidate["candidate_id"])
        self.assertEqual(sum(s["candidate"] is not None for s in slots), 1)
        self.assertTrue(all(s["candidate"] is None for s in slots[1:]))

    def test_two_targets_receive_one_identical_molecule_and_frozen_search_seeds(self):
        observations = []
        def fake(molecule, preparation, seed, destination, input_root):
            from rdkit import Chem
            observations.append((Chem.MolToSmiles(molecule, isomericSmiles=True), molecule.GetConformer().GetPositions().copy(), seed))
            return dict(success=True, vina_dock_raw=-9.0 if len(observations) == 1 else -7.0)
        with patch.object(score.dock, "molecular_side", side_effect=fake) as docking:
            result = self.scorer.score(record())
            self.assertEqual(docking.call_count, 2)
        self.assertEqual(result["MaxVina"], -7.0)
        self.assertAlmostEqual(result["objective"], -7.0 + 10 * (1 - result["QED"]))
        self.assertEqual(observations[0][0], observations[1][0])
        import numpy as np
        np.testing.assert_array_equal(observations[0][1], observations[1][1])
        self.assertEqual([x[2] for x in observations], score.search_seeds(0, 0)["dock_seeds"])
        self.assertTrue((Path(result["receipt_path"]).parent / "initialization/coordinates.npy").is_file())
        self.assertIsNone(result["UniqueJointHit"])

    def test_optional_slurm_policy_blocks_search_and_final_before_dock(self):
        with patch.dict(os.environ, MOLDUET_REQUIRE_SLURM="1"):
            for phase, task in (("search", None), ("final", self.scorer.tasks[0, 0])):
                with self.subTest(phase=phase), patch.object(score.dock, "molecular_side") as docking:
                    with self.assertRaisesRegex(RuntimeError, "requires an allocated Slurm job"):
                        self.scorer._score(record(), phase, task)
                    docking.assert_not_called()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_optional_slurm_policy_accepts_allocation(self):
        with patch.dict(os.environ, MOLDUET_REQUIRE_SLURM="1", SLURM_JOB_ID="test-allocation"):
            with patch.object(score.dock, "molecular_side", return_value=dict(success=True, vina_dock_raw=-7.0)):
                result = self.scorer.score(record())
        self.assertEqual(result["status"], "scored")

    def test_invalid_slurm_policy_is_not_silently_ignored(self):
        with patch.dict(os.environ, MOLDUET_REQUIRE_SLURM="required"):
            with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                self.scorer.score(record())

    def test_failed_dock_is_not_a_finite_selectable_objective(self):
        with patch.object(score.dock, "molecular_side", return_value=dict(success=False, error="fixture failure")):
            result = self.scorer.score(record())
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["objective"])
        self.assertFalse(result["DHA"])
        self.assertTrue(Path(result["receipt_path"]).is_file())

    def test_cached_completed_score_is_verified_and_never_redocked(self):
        candidate = record()
        with patch.object(score.dock, "molecular_side", return_value=dict(success=True, vina_dock_raw=-7.0)):
            first = self.scorer.score(candidate)
        with patch.object(score.dock, "molecular_side") as docking:
            second = self.scorer.score(candidate)
            docking.assert_not_called()
        self.assertEqual(first, second)
        graph = Path(first["receipt_path"]).parent / "identity.rdkit.bin"
        graph.write_bytes(b"corrupt")
        with self.assertRaisesRegex(AssertionError, "artifact changed"):
            self.scorer.score(candidate)

    def test_duplicate_fixed_identity_cannot_get_another_search(self):
        with patch.object(score.dock, "molecular_side", return_value=dict(success=True, vina_dock_raw=-7.0)):
            self.scorer.score(record())
        with self.assertRaisesRegex(AssertionError, "duplicate fixed identity"):
            self.scorer.score(record(oracle=1, proposal=1))

    def test_partial_search_is_not_automatically_repeated(self):
        candidate = record()
        path = self.output / "search/pair_000" / candidate["candidate_id"]
        path.mkdir(parents=True)
        (path / "SCORE_STARTED.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "refusing automatic repeat"):
            self.scorer.score(candidate)

    def test_storage_failure_aborts_instead_of_creating_bad_fitness(self):
        with patch.object(score.dock, "initialize", side_effect=OSError("fixture storage failure")):
            with self.assertRaisesRegex(OSError, "storage failure"):
                self.scorer.score(record())
        receipt = self.output / "search/pair_000/GraphGA__R10_p000_q000000/result.json"
        self.assertFalse(receipt.exists())

    def test_initializer_propagates_storage_errors(self):
        with patch.object(Path, "write_bytes", side_effect=OSError("fixture disk failure")):
            with self.assertRaisesRegex(OSError, "disk failure"):
                score.dock.initialize("CCCO", 41000000, self.output / "initialization")

    def test_final_uses_frozen_r10_slot_seeds_and_separate_outputs(self):
        candidate = record()
        task = self.scorer.tasks[0, 31]
        with patch.object(score.dock, "molecular_side", return_value=dict(success=True, vina_dock_raw=-7.0)) as docking:
            result = self.scorer._score(candidate, "final", task)
        self.assertEqual(result["seeds"]["dock_seeds"], task["dock_seeds"])
        self.assertEqual([call.args[2] for call in docking.call_args_list], task["dock_seeds"])
        self.assertNotEqual(result["seeds"], score.search_seeds(0, 0))
        self.assertEqual(result["slot_index"], 31)
        self.assertIn("final", Path(result["receipt_path"]).parts)

    def test_search_above_final_bound_keeps_frozen_objective_and_cache(self):
        candidate = record()
        with patch.object(score.dock, "molecular_side", side_effect=[
                dict(success=True, vina_dock_raw=21.0), dict(success=True, vina_dock_raw=-8.0)]):
            result = self.scorer.score(candidate)
        self.assertEqual(result["status"], "scored")
        self.assertTrue(result["dual_Dock"])
        self.assertEqual(result["MaxVina"], 21.0)
        self.assertAlmostEqual(result["objective"], 21.0 + 10 * (1 - result["QED"]))
        self.assertNotIn("score_upper_bound_kcal_mol", result)
        self.assertNotIn("raw_MaxVina", result)
        with patch.object(score.dock, "molecular_side") as docking:
            cached = self.scorer.score(candidate)
            docking.assert_not_called()
        self.assertEqual(cached, result)

    def test_final_score_retains_raw_values_and_includes_exact_boundary(self):
        candidate = record()
        for slot, value in enumerate((21.0, 20.0)):
            with self.subTest(value=value), patch.object(score.dock, "molecular_side", side_effect=[
                    dict(success=True, vina_dock_raw=value), dict(success=True, vina_dock_raw=-8.0)]):
                result = self.scorer._score(candidate, "final", self.scorer.tasks[0, slot])
            self.assertEqual([result["VinaA"], result["VinaB"]], [value, -8.0])
            self.assertTrue(result["raw_dual_Dock"])
            self.assertEqual(result["raw_MaxVina"], value)
            self.assertEqual(result["dual_Dock"], value == 20.0)
            self.assertEqual(result["MaxVina"], 20.0 if value == 20.0 else None)
            self.assertEqual(result["status"], "scored" if value == 20.0 else "failed")
            score.verify_receipt(result["receipt_path"], result["request_sha256"])

    def test_legacy_final_cache_is_reclassified_without_redocking(self):
        candidate = record()
        task = self.scorer.tasks[0, 0]
        with patch.object(score.dock, "molecular_side", side_effect=[
                dict(success=True, vina_dock_raw=21.0), dict(success=True, vina_dock_raw=-8.0)]):
            first = self.scorer._score(candidate, "final", task)
        path = Path(first["receipt_path"])
        legacy = score.dock.read(path)
        for name in ("raw_dual_Dock", "raw_MaxVina", "raw_DHA", "score_upper_bound_kcal_mol", "failure_reason"):
            legacy.pop(name)
        legacy.update(status="scored", failure_stage=None, dual_Dock=True, MaxVina=21.0,
                      objective=21.0 + 10 * (1 - legacy["QED"]))
        score.dock.dump(path, legacy)
        before = score.digest(path)
        with patch.object(score.dock, "molecular_side") as docking:
            current = self.scorer._score(candidate, "final", task)
            repeated = self.scorer._score(candidate, "final", task)
            docking.assert_not_called()
        self.assertFalse(current["dual_Dock"])
        self.assertIsNone(current["MaxVina"])
        self.assertEqual(current["raw_MaxVina"], 21.0)
        self.assertEqual(current["artifacts"], legacy["artifacts"])
        self.assertEqual(current["request_sha256"], legacy["request_sha256"])
        self.assertNotEqual(before, current["receipt_sha256"])
        self.assertEqual(current["receipt_sha256"], score.digest(path))
        self.assertEqual(current, repeated)
        self.assertEqual(score.verify_receipt(path)["dual_Dock"], False)
        (path.parent / "identity.rdkit.bin").write_bytes(b"corrupt")
        with self.assertRaisesRegex(AssertionError, "artifact changed"):
            self.scorer._score(candidate, "final", task)

    def test_summary_reclassifies_legacy_final_rows_and_retains_denominators(self):
        from rdkit import Chem
        rows = [dict(model="Graph-GA", phase="final", id=f"p{p}r{r}", pair_index=p,
                     slot_index=r, molecular_valid=False, dual_Dock=False,
                     reference_complete=True, DHA=False, candidate_id=None,
                     failure_stage="selection_unfilled") for p in range(10) for r in range(32)]
        props = score.molecular_properties(Chem.MolFromSmiles("CCCO"))
        for slot, value in enumerate((21.0, 20.0)):
            rows[slot].update(molecular_valid=True, dual_Dock=True, MaxVina=value,
                              candidate_id=f"q{slot}", canonical_isomeric_smiles="CCCO", properties=props,
                              failure_stage=None, sides=[dict(success=True, vina_dock_raw=value),
                                                        dict(success=True, vina_dock_raw=-8.0)])
        result = score.summarize_final(rows)
        self.assertEqual(result["attempts"], 320)
        self.assertEqual(result["DHA_denominator"], 320)
        self.assertEqual(result["valid"], 2)
        self.assertEqual(result["raw_dual_Dock"], 2)
        self.assertEqual(result["dual_Dock"], 1)
        self.assertEqual(result["MaxVina"]["mean"], 20.0)
        self.assertEqual(result["failure_stages"]["score_above_upper_bound"], 1)
        self.assertEqual(result["unfilled_slots"], 318)
        self.assertTrue(rows[0]["dual_Dock"])

    def test_unfilled_final_slots_keep_all_320_in_denominator(self):
        rows = [dict(model="Graph-GA", phase="final", id=f"p{p}r{r}", pair_index=p,
                     slot_index=r, molecular_valid=False, dual_Dock=False,
                     reference_complete=True, DHA=False, candidate_id=None,
                     failure_stage="selection_unfilled") for p in range(10) for r in range(32)]
        result = score.summarize_final(rows)
        self.assertEqual(result["attempts"], 320)
        self.assertEqual(result["DHA_denominator"], 320)
        self.assertEqual(result["unfilled_slots"], 320)
        self.assertEqual(result["DHA_percent"], 0)


if __name__ == "__main__":
    unittest.main()
