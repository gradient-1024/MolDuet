"""Frozen MolDuet chemistry and molecular Dock helpers used by Graph-GA.

The Dock settings and ETKDG/MMFF preparation are copied from the frozen
evaluator. Unspecified stereo and 3D stereo-identity differences are diagnostic,
not extra admission filters. Storage and memory failures propagate instead of
being misclassified as molecular failures. No model-specific
LaMGen generation/decoding or summary logic is imported.
"""
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def chemistry_imports():
    # RDKit must be imported before Vina's Boost libraries (see the existing
    # portable MolDuet scorer). Do not reverse this order.
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import AllChem, Crippen, Descriptors, QED, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from sa_score import sascorer
    RDLogger.DisableLog("rdApp.*")
    return Chem, rdBase, AllChem, Crippen, Descriptors, QED, rdMolDescriptors, MurckoScaffold, sascorer


def check_environment():
    Chem, rdBase, *_, sascorer = chemistry_imports()
    versions = {"rdkit": rdBase.rdkitVersion}
    for name in ("numpy", "meeko", "vina"):
        versions[name] = importlib.metadata.version(name)
    expected = {"rdkit": "2024.03.4", "numpy": "1.26.4", "meeko": "0.5.1", "vina": "1.2.7"}
    if versions != expected:
        raise RuntimeError(f"Evaluation environment differs from frozen protocol: {versions}; expected {expected}")
    scorer_path = Path(__file__).resolve().parent / "sa_score" / "sascorer.py"
    if Path(sascorer.__file__).resolve() != scorer_path.resolve():
        raise RuntimeError("Graph-GA requires its bundled RDKit SA_Score implementation")
    # Load the bundled fragment table and exercise the scorer in this runtime.
    sascorer.readFragmentScores()
    value = sascorer.calculateScore(Chem.MolFromSmiles("CCO"))
    if not math.isfinite(value) or not 1 <= value <= 10:
        raise RuntimeError("Bundled SA_Score failed its molecular scoring check")
    return versions


def initialize(identity, seed, destination):
    Chem, rdBase, AllChem, *_ = chemistry_imports()
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    result = dict(success=False, identity=identity, embedding_seed=seed,
                  rdkit=rdBase.rdkitVersion, method="ETKDGv3 + MMFF94s(maxIters=200)")
    try:
        mol = Chem.MolFromSmiles(identity)
        assert mol is not None, "canonical identity not parseable"
        assert len(Chem.GetMolFrags(mol)) == 1 and not any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        connectivity = Chem.MolToSmiles(mol, isomericSmiles=False)
        result["input_stereo_complete"] = all(str(s.specified) == "Specified" for s in Chem.FindPotentialStereo(mol))
        mol = Chem.AddHs(mol)
        parameters = AllChem.ETKDGv3()
        parameters.randomSeed = int(seed)
        parameters.numThreads = 1
        parameters.enforceChirality = True
        assert int(AllChem.EmbedMolecule(mol, parameters)) == 0, "ETKDG embedding failed"
        assert AllChem.MMFFHasAllMoleculeParams(mol), "MMFF parameters unavailable"
        status = int(AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=200))
        assert status >= 0, "MMFF preparation failed"
        check = Chem.RemoveHs(Chem.Mol(mol))
        assert Chem.MolToSmiles(check, isomericSmiles=False) == connectivity, "initialized conformer changed chemical connectivity"
        # Keep this audit diagnostic separate from Dock admission. A partial
        # input can gain a 3D assignment during embedding, and distorted or
        # unsupported stereo can remain unresolved without invalidating its
        # molecular graph. Actual embedding/MMFF/PDBQT failures remain failures.
        result.update(initialized_stereo_identity=None, stereo_identity_matches_request=None,
                      initialized_stereo_complete=None, stereo_diagnostic_error=None)
        try:
            Chem.RemoveStereochemistry(check)
            Chem.AssignStereochemistryFrom3D(check, replaceExistingTags=True)
            Chem.AssignStereochemistry(check, cleanIt=True, force=True)
            observed = Chem.MolToSmiles(check, isomericSmiles=True)
            result.update(initialized_stereo_identity=observed,
                          stereo_identity_matches_request=observed == canonical,
                          initialized_stereo_complete=all(str(s.specified) == "Specified" for s in Chem.FindPotentialStereo(check)))
        except (OSError, MemoryError, ImportError):
            raise
        except Exception as error:
            result["stereo_diagnostic_error"] = f"{type(error).__name__}: {error}"
        (dest / "standardized.bin").write_bytes(mol.ToBinary())
        Chem.MolToMolFile(mol, str(dest / "standardized.sdf"))
        result.update(success=True, canonical_identity=canonical,
                      MMFF_converged=status == 0, MMFF_status=status, heavy_atoms=mol.GetNumHeavyAtoms())
    except (OSError, MemoryError):
        raise
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    dump(dest / "INITIALIZATION.json", result)
    return result


def molecular_side(molecule, preparation, seed, destination, input_root):
    Chem, *_ = chemistry_imports()
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from vina import Vina
    import numpy as np
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "DOCKING.json"
    if receipt.exists():
        return read(receipt)
    result = dict(success=False, seed=seed, exhaustiveness=8, n_poses=9, cpu=1,
                  box_size=[20, 20, 20], center=preparation["center"],
                  receptor=preparation["pdbqt"], native_score_prerequisite=False, docking_calls=0)
    tick = time.perf_counter()
    stage = "ligand_preparation"
    try:
        assert not (dest / "DOCK_CALL_STARTED.json").exists(), "previous Dock search started; no automatic repeated search"
        mol = Chem.Mol(molecule)
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        xyz = mol.GetConformer().GetPositions()
        xyz += np.array(preparation["center"]) - xyz[heavy].mean(0)
        for i, value in enumerate(xyz):
            mol.GetConformer().SetAtomPosition(i, value)
        Chem.MolToMolFile(mol, str(dest / "input.sdf"))
        setups = MoleculePreparation(rigid_macrocycles=True).prepare(mol)
        assert len(setups) == 1
        text, ok, error = PDBQTWriterLegacy.write_string(setups[0], add_index_map=True)
        assert ok, error
        (dest / "input.pdbqt").write_text(text, encoding="utf-8")
        receptor = Path(input_root) / preparation["pdbqt"]
        vina = Vina(sf_name="vina", seed=seed, verbosity=0, cpu=1)
        vina.set_receptor(str(receptor))
        vina.set_ligand_from_file(str(dest / "input.pdbqt"))
        vina.compute_vina_maps(center=preparation["center"], box_size=[20, 20, 20])
        stage = "search"
        dump(dest / "DOCK_CALL_STARTED.json", dict(seed=seed, exhaustiveness=8, n_poses=9, calls=1))
        vina.dock(exhaustiveness=8, n_poses=9)
        energies = vina.energies(n_poses=9)
        assert len(energies) and all(math.isfinite(float(x)) for row in energies for x in row)
        score = float(energies[0][0])
        assert score == min(float(row[0]) for row in energies)
        dump(dest / "ENERGIES.json", dict(energies=energies.tolist(), best_affinity=score,
                                         requested_poses=9, returned_poses=len(energies)))
        (dest / "dock.pdbqt").write_text(vina.poses(n_poses=9), encoding="utf-8")
        result.update(success=True, vina_dock_raw=score, stage="completed", docking_calls=1)
    except (OSError, MemoryError):
        raise
    except Exception as error:
        result.update(stage=stage, error=f"{type(error).__name__}: {error}",
                      docking_calls=int((dest / "DOCK_CALL_STARTED.json").exists()))
    result["seconds"] = time.perf_counter() - tick
    dump(receipt, result)
    return result


def classify_affinity(side_results, references):
    complete = all(r["success"] for r in references)
    dual = len(side_results) == 2 and all(s.get("success") and isinstance(s.get("vina_dock_raw"), (int, float))
                                        and math.isfinite(s["vina_dock_raw"]) for s in side_results)
    score = max(s["vina_dock_raw"] for s in side_results) if dual else None
    dha = bool(dual and all(side_results[s]["vina_dock_raw"] < references[s]["score"] for s in (0, 1))) if complete else None
    return dict(dual_Dock=dual, MaxVina=score, reference_complete=complete, DHA=dha)
