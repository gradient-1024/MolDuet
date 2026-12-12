"""Graph-GA search scoring and separately frozen final DP-E evaluation.

Search minimizes max(Vina_A, Vina_B) + 10*(1-QED). Failed candidates have no
finite objective and cannot be selected. One molecular identity is retained
before scoring and used for both receptors. Specified stereo is preserved;
unresolved toolkit stereo is recorded without an extra completeness gate.
Final slots use the
original frozen DP-E seeds; they are never filled/reordered using final scores.
"""
import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time

import frozen_docking as dock

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY))
from analysis.dock_acceptance import accepted_dual_score, score_upper_bound

MODEL = "Graph-GA"
STEREO_POLICY = "preserve specified stereo; retain one seeded assignment when enumeration completes, otherwise retain original partial identity; no stereo-completeness exclusion or embedding-based isomer selection"
NA_METRICS = ("raw", "local", "paired_native_stereo", "paired_native_geometry",
              "StrictDHA", "JointHit", "UniqueJointHit")


def check_execution_context():
    """Optionally require a Slurm allocation; local CPU execution is the default."""
    required = os.environ.get("MOLDUET_REQUIRE_SLURM", "0")
    if required not in {"0", "1"}:
        raise ValueError("MOLDUET_REQUIRE_SLURM must be 0 or 1")
    if required == "1" and not os.environ.get("SLURM_JOB_ID", "").strip():
        raise RuntimeError("MOLDUET_REQUIRE_SLURM=1 requires an allocated Slurm job")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def identity_seed_for(canonical_input_smiles):
    value = hashlib.sha256(("GraphGA-R10-v1|identity|" + canonical_input_smiles).encode()).hexdigest()
    return 1 + int(value[:8], 16) % 2147483646


def prepare_identity(smiles, identity_seed=None):
    """Fix at most one stereo assignment; this performs no embedding/scoring."""
    Chem, *_ = dock.chemistry_imports()
    result = dict(status="invalid", original_smiles=smiles, stereo_policy=STEREO_POLICY,
                  canonical_input_smiles=None, canonical_isomeric_smiles=None,
                  canonical_connectivity=None, identity_seed=identity_seed)
    try:
        graph = Chem.MolFromSmiles(smiles)
        assert graph is not None and graph.GetNumAtoms() > 0, "invalid or empty SMILES"
        graph = Chem.RemoveHs(graph)
        for atom in graph.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.SanitizeMol(graph)
        Chem.AssignStereochemistry(graph, cleanIt=True, force=True)
        assert len(Chem.GetMolFrags(graph)) == 1, "disconnected graph"
        assert not any(a.GetNumRadicalElectrons() for a in graph.GetAtoms()), "radical graph"
        assert not graph.GetStereoGroups(), "enhanced stereo groups require a separately defined identity protocol"
        canonical = Chem.MolToSmiles(graph, canonical=True, isomericSmiles=True)
        # Canonical atom ordering makes the seeded stereo choice independent
        # of the order in which an equivalent proposal SMILES was written.
        graph = Chem.MolFromSmiles(canonical)
        seed = identity_seed_for(canonical)
        if identity_seed is not None:
            assert int(identity_seed) == seed, "identity seed differs from the fixed canonical-graph rule"
        result.update(canonical_input_smiles=canonical, identity_seed=seed)
        unresolved = [dict(type=str(s.type), center=int(s.centeredOn))
                      for s in Chem.FindPotentialStereo(graph) if str(s.specified) != "Specified"]
        result["unspecified_stereo_before"] = unresolved
        from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
        options = StereoEnumerationOptions(tryEmbedding=False, onlyUnassigned=True,
                    maxIsomers=1, rand=random.Random(seed), unique=True)
        # A toolkit enumeration limitation is not chemical invalidity. In
        # particular RDKit 2024.03.4 can fail on implicit-H imines and cannot
        # fully represent some cumulene stereochemistry. Do not optimize or
        # repeatedly sample isomers to repair these cases: retain the original
        # specified/unspecified identity and let normal preparation proceed.
        fixed = Chem.Mol(graph)
        assignment_status = "already_specified" if not unresolved else "assigned_one"
        enumeration_error = None
        try:
            assigned = next(EnumerateStereoisomers(graph, options=options))
            Chem.AssignStereochemistry(assigned, cleanIt=True, force=True)
            remaining = [s for s in Chem.FindPotentialStereo(assigned) if str(s.specified) != "Specified"]
            if remaining:
                assignment_status = "partial_preserved"
                enumeration_error = "enumeration retained unspecified stereo; original partial identity preserved"
            elif not assigned.HasSubstructMatch(graph, useChirality=True):
                assignment_status = "partial_preserved"
                enumeration_error = "enumeration did not preserve specified stereo; original identity preserved"
            else:
                fixed = assigned
        except (OSError, MemoryError, ImportError):
            raise
        except Exception as error:
            assignment_status = "partial_preserved"
            enumeration_error = f"{type(error).__name__}: {error}"
        assert fixed.HasSubstructMatch(graph, useChirality=True), "specified precursor stereochemistry changed"
        identity = Chem.MolToSmiles(fixed, canonical=True, isomericSmiles=True)
        connectivity = Chem.MolToSmiles(fixed, canonical=True, isomericSmiles=False)
        assert connectivity == Chem.MolToSmiles(graph, canonical=True, isomericSmiles=False)
        after = [dict(type=str(s.type), center=int(s.centeredOn))
                 for s in Chem.FindPotentialStereo(fixed) if str(s.specified) != "Specified"]
        result.update(status="prepared", canonical_isomeric_smiles=identity,
                      canonical_connectivity=connectivity, fixed_variants=1,
                      stereo_assignment_status=assignment_status, enumeration_error=enumeration_error,
                      unspecified_stereo_after=after, stereo_complete=not after)
    except (OSError, MemoryError, ImportError):
        raise
    except Exception as error:
        result["failure_reason"] = f"{type(error).__name__}: {error}"
    return result


def molecular_properties(graph):
    _, _, _, Crippen, Descriptors, QED, rdMolDescriptors, Murcko, sa = dock.chemistry_imports()
    return dict(MW=Descriptors.MolWt(graph), logP=Crippen.MolLogP(graph),
                TPSA=rdMolDescriptors.CalcTPSA(graph), rotatable_bonds=rdMolDescriptors.CalcNumRotatableBonds(graph),
                QED=QED.qed(graph), SA_raw=float(sa.calculateScore(graph)), heavy_atoms=graph.GetNumHeavyAtoms(),
                scaffold=Murcko.MurckoScaffoldSmiles(mol=graph, includeChirality=False) or "[ACYCLIC]")


def load_frozen_manifest(path, check_files=True):
    path = Path(path).resolve()
    manifest = dock.read(path)
    base = Path(__file__).resolve().parents[3] if manifest.get("path_basis") == "repository_root" else path.parent
    tasks = [t for t in manifest["tasks"] if t["dataset"] == "R10"]
    assert len(tasks) == 320 and {(t["pair"], t["replicate"]) for t in tasks} == {(p, r) for p in range(10) for r in range(32)}
    assert manifest["protocol"]["exhaustiveness"] == 8 and manifest["protocol"]["n_poses"] == 9
    assert manifest["protocol"]["box_size"] == [20, 20, 20] and manifest["protocol"]["cpu_per_dock"] == 1
    for task in tasks:
        p, r = task["pair"], task["replicate"]
        assert task["dock_seeds"] == [9100000 + (r // 10) * 2000 + p * 20 + (r % 10) * 2 + s for s in (0, 1)]
        assert task["embedding_seed"] == 12710000 + p * 100 + r
        assert task["reference_complete"] is True
        for target in task["receptors"]:
            prep, ref = manifest["receptors"][target], manifest["references"][target]
            assert prep["box_size"] == [20, 20, 20] and len(prep["center"]) == 3
            assert ref["success"] is True and math.isfinite(ref["score"])
    targets = {t for task in tasks for t in task["receptors"]}
    assert len(targets) == 20
    for target in targets:
        prep, ref = manifest["receptors"][target], manifest["references"][target]
        receptor = (base / prep["pdbqt"]).resolve()
        reference = (base / ref.get("reference_record",ref.get("receipt", ""))).resolve()
        if check_files:
            if not receptor.is_file():
                raise FileNotFoundError(f"Extract the receptor/reference release asset first: {receptor}")
            if "sha256" in prep:
                assert digest(receptor) == prep["sha256"]
            result = dock.read(reference)
            assert result["success"] is True and result["vina_dock_raw"] == ref["score"]
        prep["pdbqt"] = str(receptor)
    return manifest, {(t["pair"], t["replicate"]): t for t in tasks}


def search_seeds(pair_index, oracle_index):
    # This reserves disjoint seed blocks; the actual charged search budget is
    # separately frozen by the driver (100/250/1000 are all supported).
    assert 0 <= pair_index < 10 and 0 <= oracle_index < 5000
    return dict(embedding_seed=41000000 + pair_index * 10000 + oracle_index,
                dock_seeds=[42000000 + pair_index * 10000 + 2 * oracle_index + side for side in (0, 1)])


def lock_claim(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(record, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())


def artifact_hashes(directory):
    return {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name not in {"result.json"} and not p.name.endswith(".partial")}


def verify_receipt(path, expected_record_digest=None):
    path = Path(path)
    result = dock.read(path)
    if expected_record_digest is not None:
        assert result["request_sha256"] == expected_record_digest, "completed score belongs to a different request"
    for name, expected in result["artifacts"].items():
        file = (path.parent / name).resolve()
        assert file.is_relative_to(path.parent.resolve())
        assert digest(file) == expected, f"score artifact changed: {name}"
    return result


def apply_final_score_policy(row):
    """Classify final raw scores under the current benchmark acceptance rule.

    Search objectives and search receipts retain their frozen, unfiltered score
    domain. Side outcomes, present in old final receipts too, distinguish an
    actual finite dual score from a failed search with a leftover numeric value.
    """
    assert row["phase"] == "final"
    result = dict(row)
    sides = row.get("sides", [])
    scores = [s.get("vina_dock_raw") for s in sides]
    raw_dual = bool(row["molecular_valid"] and len(sides) == 2
                    and all(s.get("success") for s in sides)
                    and all(type(x) in (int, float) and math.isfinite(x) for x in scores))
    raw_score = max(scores) if raw_dual else None
    raw_dha = row.get("raw_DHA", row["DHA"]) if raw_dual else (False if row["reference_complete"] else None)
    accepted = bool(raw_dual and accepted_dual_score(scores))
    result.update(raw_dual_Dock=raw_dual, raw_MaxVina=raw_score, raw_DHA=raw_dha,
                  score_upper_bound_kcal_mol=score_upper_bound(), dual_Dock=accepted,
                  MaxVina=raw_score if accepted else None,
                  DHA=bool(accepted and raw_dha) if row["reference_complete"] else None)
    if raw_dual and not accepted:
        result.update(status="failed", failure_stage="score_above_upper_bound", objective=None,
                      failure_reason=f"MaxVina {raw_score} exceeds the benchmark upper bound {score_upper_bound()} kcal/mol")
    return result


class DualTargetScorer:
    def __init__(self, manifest_path, output_root, check_runtime=True):
        self.manifest_path = Path(manifest_path).resolve()
        self.output_root = Path(output_root).resolve()
        self.manifest, self.tasks = load_frozen_manifest(self.manifest_path)
        self.manifest_sha256 = digest(self.manifest_path)
        self.runtime = dock.check_environment() if check_runtime else None
        self._pool = None
        self._workers = None

    def score(self, identity_record):
        """Score one new fixed identity; the caller owns budget/cache accounting."""
        return self._score(identity_record, phase="search")

    def score_many(self, records, workers=24):
        assert 1 <= workers <= 30
        if hasattr(os, "sched_getaffinity"):
            assert workers <= len(os.sched_getaffinity(0))
        if not records:
            return []
        if workers == 1:
            return [self.score(r) for r in records]
        if self._pool is None:
            self._workers = workers
            self._pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        assert self._workers == workers, "worker count cannot change within a search run"
        arguments = [(str(self.manifest_path), str(self.output_root), r, None) for r in records]
        return list(self._pool.map(_worker_score, arguments))

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _score(self, record, phase, final_task=None):
        assert phase in {"search", "final"}
        check_execution_context()
        pair = int(final_task["pair"] if final_task is not None else record["pair_index"])
        assert 0 <= pair < 10
        if final_task is None:
            assert record is not None and type(record["oracle_index"]) is int
            seeds = search_seeds(pair, record["oracle_index"])
            task = self.tasks[pair, 0]
            identifier = record["candidate_id"]
            assert re.fullmatch(rf"GraphGA__R10_p{pair:03d}_q[0-9]+", identifier)
        else:
            task = final_task
            seeds = dict(embedding_seed=task["embedding_seed"], dock_seeds=task["dock_seeds"])
            identifier = f"GraphGA__R10_p{pair:03d}_r{task['replicate']:03d}"
            if record is not None:
                assert record["pair_index"] == pair
        request = dict(model=MODEL, phase=phase, record=record, pair_index=pair,
                       seeds=seeds, manifest_sha256=self.manifest_sha256,
                       final_slot=task["replicate"] if phase == "final" else None)
        request_hash = object_digest(request)
        directory = self.output_root / phase / f"pair_{pair:03d}" / identifier
        receipt = directory / "result.json"
        if receipt.exists():
            result = verify_receipt(receipt, request_hash)
            if phase == "final":
                current = apply_final_score_policy(result)
                if current != result:
                    # Upgrade only derived final fields; keep the verified raw
                    # artifacts and request, and never spend another Dock call.
                    dock.dump(receipt, current)
                result = current
            return dict(result, receipt_path=str(receipt), receipt_sha256=digest(receipt))
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "SCORE_STARTED.json").exists():
            raise RuntimeError(f"Incomplete score requires operator review; refusing automatic repeat: {directory}")
        prepared = prepare_identity(record["smiles"], record["identity_seed"]) if record is not None else None
        if record is not None:
            assert prepared["status"] == "prepared", prepared
            assert prepared["canonical_isomeric_smiles"] == record["canonical_isomeric_smiles"], "fixed identity does not match its deterministic precursor rule"
            assert record["pair_index"] == pair
            if phase == "search":
                key = hashlib.sha256(prepared["canonical_isomeric_smiles"].encode()).hexdigest()
                cache = self.output_root / "search" / f"pair_{pair:03d}" / "identity_claims" / (key + ".json")
                if cache.exists():
                    claimed = dock.read(cache)
                    assert claimed["candidate_id"] == identifier, "duplicate fixed identity must reuse the driver cache, not receive another score"
                else:
                    lock_claim(cache, dict(candidate_id=identifier, canonical_isomeric_smiles=prepared["canonical_isomeric_smiles"]))
        lock_claim(directory / "SCORE_STARTED.json", dict(request_sha256=request_hash, started_unix=time.time()))
        dock.dump(directory / "request.json", request)
        row = dict(model=MODEL, phase=phase, id=identifier, pair_index=pair, pair_id=task["pair_id"],
                   candidate_id=record["candidate_id"] if record else None,
                   slot_index=task["replicate"] if phase == "final" else None,
                   request_sha256=request_hash, manifest_sha256=self.manifest_sha256,
                   status="failed", VinaA=None, VinaB=None, MaxVina=None, QED=None, objective=None,
                   molecular_valid=False, input_prepared=False, failure_stage=None,
                   canonical_isomeric_smiles=None, canonical_connectivity=None,
                   stereochemistry_origin="pre-scoring retained Graph-GA identity; unresolved stereo allowed", stereo_policy=STEREO_POLICY,
                   native_bound_poses=False, seeds=seeds, **{key: None for key in NA_METRICS})
        sides = []
        stage = "selection_unfilled" if record is None else "identity"
        try:
            if record is None:
                raise ValueError("No eligible evolved candidate was selected for this frozen final slot")
            Chem, *_ = dock.chemistry_imports()
            graph = Chem.MolFromSmiles(prepared["canonical_isomeric_smiles"])
            original = Chem.MolFromSmiles(record["smiles"])
            (directory / "raw_graph.rdkit.bin").write_bytes(original.ToBinary())
            (directory / "identity.rdkit.bin").write_bytes(graph.ToBinary())
            dock.dump(directory / "identity.json", prepared)
            properties = molecular_properties(graph)
            row.update(molecular_valid=True, canonical_isomeric_smiles=prepared["canonical_isomeric_smiles"],
                       canonical_connectivity=prepared["canonical_connectivity"], properties=properties, QED=properties["QED"])
            stage = "ligand_initialization"
            initial = dock.initialize(prepared["canonical_isomeric_smiles"], seeds["embedding_seed"], directory / "initialization")
            row["initialization"] = initial
            assert initial["success"], initial.get("error", "ligand initialization failed")
            standardized = Chem.Mol((directory / "initialization/standardized.bin").read_bytes())
            import numpy as np
            np.save(directory / "initialization/coordinates.npy", standardized.GetConformer().GetPositions(), allow_pickle=False)
            row["input_prepared"] = True
            stage = "docking"
            for side, target in enumerate(task["receptors"]):
                sides.append(dock.molecular_side(standardized, self.manifest["receptors"][target],
                             seeds["dock_seeds"][side], directory / f"side_{side}", self.manifest_path.parent))
            for index, name in enumerate(("VinaA", "VinaB")):
                if sides[index].get("success"):
                    row[name] = sides[index]["vina_dock_raw"]
            assert all(s.get("success") for s in sides), "one or both Dock searches failed"
            row.update(status="scored", MaxVina=max(row["VinaA"], row["VinaB"]))
            row["objective"] = row["MaxVina"] + 10 * (1 - row["QED"])
            assert math.isfinite(row["objective"])
        except (OSError, MemoryError, ImportError):
            raise  # Storage/resource failures require inspection, not an adverse molecular score.
        except Exception as error:
            row.update(status="failed", failure_stage=stage, failure_reason=f"{type(error).__name__}: {error}", objective=None)
        row.update(dock.classify_affinity(sides, [self.manifest["references"][t] for t in task["receptors"]]))
        row["sides"] = sides
        if phase == "final":
            row = apply_final_score_policy(row)
        row["artifacts"] = artifact_hashes(directory)
        dock.dump(receipt, row)
        return dict(row, receipt_path=str(receipt), receipt_sha256=digest(receipt))


_SCORERS = {}


def _worker_score(args):
    manifest, output, record, final_task = args
    key = (manifest, output)
    if key not in _SCORERS:
        _SCORERS[key] = DualTargetScorer(manifest, output)
    return _SCORERS[key]._score(record, "final" if final_task is not None else "search", final_task)


def initial_library_connectivities(selection, selection_path):
    """Exclude the complete original 1000-row library, not just initial parents."""
    pool_path = (Path(selection_path).resolve().parent / selection["initial_pool_manifest_path"]).resolve()
    assert digest(pool_path) == selection["initial_pool_manifest_sha256"]
    pool = dock.read(pool_path)
    assert pool["schema_version"] == 1 and len(pool["entries"]) == 1000
    source = (pool_path.parent / pool["source"]["path"]).resolve()
    included_pool = Path(__file__).resolve().parents[1] / 'vendor' / 'jensen' / 'ZINC_first_1000.smi'
    assert source.read_text(encoding='utf-8').splitlines() == included_pool.read_text(encoding='utf-8').splitlines()
    if 'sha256' in pool['source']:
        assert digest(source) == pool['source']['sha256']
    lines = source.read_text().splitlines()
    assert len(lines) == 1000
    Chem, *_ = dock.chemistry_imports()
    connectivities = set()
    for index, (line, entry) in enumerate(zip(lines, pool["entries"])):
        assert entry["pool_index"] == index and entry["smiles"] == line.strip()
        mol = Chem.MolFromSmiles(line.strip())
        if mol is None:
            assert entry["status"] == "invalid"
            continue
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        assert entry["canonical_connectivity"] == canonical
        connectivities.add(canonical)
    return connectivities


def selection_slots(manifest_path, selection_path):
    """Validate and freeze all 320 slots before any final evaluation starts."""
    _, tasks = load_frozen_manifest(manifest_path)
    selection_path = Path(selection_path).resolve()
    selection = dock.read(selection_path)
    assert selection["schema_version"] == 1 and selection["model"] == MODEL
    initial_connectivities = initial_library_connectivities(selection, selection_path)
    pairs = {p["pair_index"]: p for p in selection["pairs"]}
    assert set(pairs) == set(range(10)) and len(selection["pairs"]) == 10
    slots = []
    for pair in range(10):
        selected = pairs[pair]
        assert selected["pair_id"] == tasks[pair, 0]["pair_id"]
        records = selected["candidates"]
        assert len(records) <= 32
        identities = set()
        for slot in range(32):
            record = records[slot] if slot < len(records) else None
            if record is not None:
                assert record.get("slot_index", slot) == slot and record["pair_index"] == pair
                assert record["origin"] == "evolved" and record["initial_pool_member"] is False
                prepared = prepare_identity(record["smiles"], record["identity_seed"])
                assert prepared["status"] == "prepared"
                assert prepared["canonical_isomeric_smiles"] == record["canonical_isomeric_smiles"]
                assert prepared["canonical_connectivity"] not in initial_connectivities, "selected graph belongs to the original 1000-member library"
                assert record["canonical_isomeric_smiles"] not in identities
                identities.add(record["canonical_isomeric_smiles"])
                source = (selection_path.parent / record["search_receipt_path"]).resolve()
                assert digest(source) == record["search_receipt_sha256"]
                score = verify_receipt(source)
                assert score["model"] == MODEL and score["phase"] == "search" and score["status"] == "scored"
                assert score["candidate_id"] == record["candidate_id"] and score["pair_index"] == pair
                assert score["canonical_isomeric_smiles"] == record["canonical_isomeric_smiles"]
                assert score["manifest_sha256"] == digest(manifest_path)
                assert math.isfinite(score["objective"])
            slots.append(dict(task=tasks[pair, slot], candidate=record))
    return selection, slots


def summarize_final(rows):
    assert len(rows) == 320 and {(r["pair_index"], r["slot_index"]) for r in rows} == {(p, s) for p in range(10) for s in range(32)}
    assert all(r["model"] == MODEL and r["phase"] == "final" and r["reference_complete"] for r in rows)
    rows = [apply_final_score_policy(r) for r in rows]
    valid = [r for r in rows if r["molecular_valid"]]
    dual = [r for r in rows if r["dual_Dock"]]
    unique = {r["canonical_isomeric_smiles"]: r for r in valid}
    scores = [r["MaxVina"] for r in dual]
    summary = dict(model=MODEL, dataset="R10", attempts=320, target_pairs=10, DHA_denominator=320,
        DHA_hits=sum(r["DHA"] is True for r in rows), DHA_percent=100 * sum(r["DHA"] is True for r in rows) / 320,
        valid=len(valid), valid_percent=100 * len(valid) / 320, dual_Dock=len(dual), dual_Dock_percent=100 * len(dual) / 320,
        raw_dual_Dock=sum(r["raw_dual_Dock"] for r in rows), score_upper_bound_kcal_mol=score_upper_bound(),
        unfilled_slots=sum(r["candidate_id"] is None for r in rows), failure_stages=dict(Counter(r["failure_stage"] for r in rows if r["failure_stage"])),
        MaxVina=dict(n=len(scores), mean=statistics.mean(scores) if scores else None, median=statistics.median(scores) if scores else None,
                     positive_count=sum(x > 0 for x in scores)), unique_molecules=len(unique),
        UniqueMolecularDHA=len({(r["pair_index"], r["canonical_isomeric_smiles"]) for r in rows if r["DHA"] is True}),
        selection="frozen evolved candidates absent from complete initial-library connectivity set; no final-score reselection",
        score_scope="independent seeds for the same frozen docking protocol, not an independent scoring function",
        **{key: None for key in NA_METRICS})
    if unique:
        Chem, *_ = dock.chemistry_imports()
        from rdkit import DataStructs
        from rdkit.Chem import rdFingerprintGenerator
        fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
        fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in unique]
        total = sum(sum(DataStructs.BulkTanimotoSimilarity(fp, fps[:i])) for i, fp in enumerate(fps) if i)
        props = [r["properties"] for r in unique.values()]
        summary.update(chemical_pool="valid retained identities including unresolved stereo, panel-wide deduplicated",
            internal_diversity=1 - total / (len(fps) * (len(fps) - 1) / 2) if len(fps) > 1 else None,
            scaffolds=len({p["scaffold"] for p in props}),
            properties={k: dict(n=len(props), mean=statistics.mean(p[k] for p in props), median=statistics.median(p[k] for p in props))
                        for k in ("MW", "logP", "TPSA", "rotatable_bonds", "SA_raw", "QED", "heavy_atoms")})
    return summary


def evaluate_final_selection(manifest_path, selection_path, output_root, workers=24):
    assert 1 <= workers <= 30
    if hasattr(os, "sched_getaffinity"):
        assert workers <= len(os.sched_getaffinity(0))
    selection, slots = selection_slots(manifest_path, selection_path)
    root = Path(output_root).resolve()
    frozen = dict(model=MODEL, selection_sha256=digest(selection_path), manifest_sha256=digest(manifest_path), slots=slots)
    frozen_path = root / "FINAL_SLOTS.json"
    if frozen_path.exists():
        assert dock.read(frozen_path) == frozen, "final selection changed after freezing"
    else:
        dock.dump(frozen_path, frozen)
    args = [(str(Path(manifest_path).resolve()), str(root), s["candidate"], s["task"]) for s in slots]
    if workers == 1:
        rows = [_worker_score(a) for a in args]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_worker_score, args))
    dock.dump(root / "FINAL_SUMMARY.json", summarize_final(rows))
    dock.dump(root / "FINAL_RESULTS.json", dict(model=MODEL, rows=rows))
    dock.dump(root / "FINAL_COMPLETE.json", dict(status="COMPLETE", model=MODEL, attempts=320,
              selection_sha256=digest(selection_path), manifest_sha256=digest(manifest_path)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--smiles", required=True)
    prep.add_argument("--identity-seed", type=int)
    validate = sub.add_parser("validate")
    validate.add_argument("--manifest", type=Path, required=True)
    validate.add_argument("--environment", action="store_true")
    score = sub.add_parser("score")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--candidate", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    final = sub.add_parser("final")
    final.add_argument("--manifest", type=Path, required=True)
    final.add_argument("--selection", type=Path, required=True)
    final.add_argument("--output", type=Path, required=True)
    final.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare_identity(args.smiles, args.identity_seed)))
    elif args.command == "validate":
        _, tasks = load_frozen_manifest(args.manifest)
        print(json.dumps(dict(model=MODEL, dataset="R10", display_dataset="DP-E", tasks=len(tasks),
                              environment=dock.check_environment() if args.environment else None)))
    elif args.command == "score":
        with DualTargetScorer(args.manifest, args.output) as scorer:
            print(json.dumps(scorer.score(dock.read(args.candidate)), allow_nan=False))
    else:
        evaluate_final_selection(args.manifest, args.selection, args.output, args.workers)


if __name__ == "__main__":
    main()
