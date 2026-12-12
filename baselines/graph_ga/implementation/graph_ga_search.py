#!/usr/bin/env python3
"""Budgeted, synchronous Graph-GA for the DP-E dual-target benchmark.

Only the MIT DOCKSTRING crossover/mutate operators are reused verbatim. The
driver adds charged initialization, deterministic ordering, one retained
identity with unresolved stereo allowed, a finite proposal cap, and transactional
proposal/RNG/oracle state.
No neural network is used. Objective: min(max(VinaA,VinaB)+10*(1-QED)).
Search scores never substitute for the independent final 32-slot evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from rdkit import Chem, rdBase

PROTOCOL = 'GraphGA-R10-v2-permissive-stereo'
IDENTITY_SEED_NAMESPACE = 'GraphGA-R10-v1'  # Preserve every previously fixed identity seed.
VENDOR = Path(__file__).resolve().parents[1] / 'vendor'
SEED_POOL = VENDOR / 'jensen' / 'ZINC_first_1000.smi'
OPERATOR_ROOT = VENDOR / 'dockstring' / 'src' / 'graph_ga'
OPERATOR_FILES = ('crossover.py', 'mutate.py')
DEFAULTS = dict(budget=512, population_size=128, offspring_size=25,
                mutation_rate=0.01, final_size=32, max_proposals=100000,
                initial_seed=40000000, base_seed=41000000)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f'Frozen artifact differs: {path}')
    else:
        atomic_json(path, value)


def verify_score_receipt(result):
    """Verify the previously frozen digest, including all scorer artifacts."""
    path = Path(result['receipt_path']).resolve()
    expected = result['receipt_sha256']
    if not path.is_file() or sha256(path) != expected:
        raise RuntimeError('Search receipt digest differs from the frozen score')
    from scoring_adapter import verify_receipt
    receipt = verify_receipt(path, result.get('request_sha256'))
    for key in ('candidate_id', 'canonical_isomeric_smiles', 'status', 'objective', 'VinaA', 'VinaB', 'QED'):
        if receipt.get(key) != result.get(key):
            raise RuntimeError(f'Cached scoring field differs from its authoritative receipt: {key}')
    return path


def rng_state():
    state = np.random.get_state()
    return dict(python=json.loads(json.dumps(random.getstate())),
                numpy=[state[0], state[1].tolist(), state[2], state[3], state[4]])


def restore_rng(state):
    def nested_tuple(value):
        return tuple(nested_tuple(x) for x in value) if isinstance(value, list) else value
    random.setstate(nested_tuple(state['python']))
    ns = state['numpy']
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))


def canonical_precursor(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError('unparseable_or_empty_graph')
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
    return (Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True),
            Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False))


def identity_seed(canonical_smiles):
    text = f'{IDENTITY_SEED_NAMESPACE}|identity|{canonical_smiles}'
    return 1 + int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 2147483646


def prepare_preserving_rng(smiles, prepare):
    before = rng_state()
    try:
        canonical, connectivity = canonical_precursor(smiles)
        prepared = prepare(canonical, identity_seed(canonical))
        return dict(prepared, smiles=smiles, canonical_input_smiles=canonical,
                    canonical_connectivity=connectivity, identity_seed=identity_seed(canonical))
    except (ValueError, RuntimeError) as error:
        return dict(status='invalid', smiles=smiles, failure_reason=f'{type(error).__name__}: {error}')
    finally:
        restore_rng(before)


def build_initial_pool(path, output, prepare, config):
    path, output = Path(path).resolve(), Path(output).resolve()
    if path.read_text(encoding='utf-8').splitlines() != SEED_POOL.read_text(encoding='utf-8').splitlines():
        raise ValueError('Seed pool differs from the included Jensen source')
    lines = path.read_text(encoding='utf-8').splitlines()
    if len(lines) != 1000 or any(not line.strip() for line in lines):
        raise ValueError('Expected the complete public 1000-line starting pool')
    entries, eligible, identities = [], [], set()
    for index, line in enumerate(lines):
        # The pinned upstream file contains only SMILES, no target labels.
        prepared = prepare_preserving_rng(line.strip(), prepare)
        entry = dict(prepared, pool_index=index)
        entries.append(entry)
        if prepared['status'] == 'prepared':
            identity = prepared['canonical_isomeric_smiles']
            if identity not in identities:
                identities.add(identity)
                eligible.append(index)
    if len(eligible) < config['population_size']:
        raise RuntimeError('Starting pool does not contain enough distinct prepared identities')
    selection = random.Random(config['initial_seed']).sample(eligible, config['population_size'])
    result = dict(schema_version=1, protocol_id=PROTOCOL,
                  source=dict(path=os.path.relpath(path, output.parent).replace('\\', '/'),
                              sha256=sha256(path), commit='4b49f1822c5190e8b2bbb8b7403eed30af9e50fd',
                              url='https://github.com/jensengroup/GB_GA/blob/4b49f1822c5190e8b2bbb8b7403eed30af9e50fd/ZINC_first_1000.smi'),
                  selection_seed=config['initial_seed'], selection='uniform_without_replacement_no_activity_labels',
                  entries=entries, initial_population=selection)
    immutable_json(output, result)
    return result


class OfficialOperators:
    def __init__(self, source_root):
        source_root = Path(source_root).resolve()
        for name in OPERATOR_FILES:
            if (source_root / 'graph_ga' / name).read_text(encoding='utf-8') != (OPERATOR_ROOT / name).read_text(encoding='utf-8'):
                raise ValueError(f'Operator differs from the included DOCKSTRING source: {name}')
        sys.path.insert(0, str(source_root))
        self.co = importlib.import_module('graph_ga.crossover')
        self.mu = importlib.import_module('graph_ga.mutate')
        for module in (self.co, self.mu):
            if not Path(module.__file__).resolve().is_relative_to(source_root):
                raise RuntimeError('A different graph_ga package is already imported')

    def reproduce(self, parent_a, parent_b, mutation_rate, directory):
        # The upstream operator kekulizes in place; reconstruct independent copies.
        child = self.co.crossover(Chem.MolFromSmiles(parent_a), Chem.MolFromSmiles(parent_b))
        result = {'operator': 'DOCKSTRING verbatim crossover then mutate',
                  'mutation_rate': mutation_rate, 'crossover_returned_molecule': child is not None}
        if child is None:
            return None, result
        binary = child.ToBinary()
        (directory / 'after_crossover.rdkit.bin').write_bytes(binary)
        result['after_crossover_sha256'] = hashlib.sha256(binary).hexdigest()
        result['after_crossover_smiles'] = Chem.MolToSmiles(child, isomericSmiles=True)
        result['rng_before_mutation'] = rng_state()
        child = self.mu.mutate(child, mutation_rate)
        result['mutation_returned_molecule'] = child is not None
        if child is None:
            return None, result
        binary = child.ToBinary()
        (directory / 'raw_proposal.rdkit.bin').write_bytes(binary)
        result['raw_proposal_sha256'] = hashlib.sha256(binary).hexdigest()
        smiles = Chem.MolToSmiles(child, isomericSmiles=True)
        result['mutation_changed_smiles'] = smiles != result['after_crossover_smiles']
        return smiles, result


class Search:
    def __init__(self, directory, pair_index, pair_id, pool, config, scorer, prepare,
                 operators, fingerprint, workers=30, after_proposal_commit=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.directory / 'state.json'
        self.pair, self.pair_id, self.pool, self.config = pair_index, pair_id, pool, dict(config)
        self.scorer, self.prepare, self.operators = scorer, prepare, operators
        self.fingerprint, self.workers = fingerprint, workers
        self.after_proposal_commit = after_proposal_commit
        self.seed_connectivities = {r['canonical_connectivity'] for r in pool['entries']
                                    if 'canonical_connectivity' in r}
        if self.checkpoint.exists():
            self.state = read_json(self.checkpoint)
            if (self.state['fingerprint'] != fingerprint or self.state['config'] != self.config
                    or self.state['pair_index'] != pair_index or self.state['pool_sha256'] != digest(pool)):
                raise RuntimeError('Search checkpoint belongs to a different frozen protocol')
        else:
            random.seed(config['base_seed'] + pair_index)
            np.random.seed(config['base_seed'] + pair_index)
            self.state = dict(schema_version=1, fingerprint=fingerprint, config=self.config,
                              pair_index=pair_index, pair_id=pair_id, pool_sha256=digest(pool),
                              rng=rng_state(), initialized=False, generation=0, pending=None,
                              next_proposal=0, oracle_count=0, cache={}, population=[],
                              history=[], completed=False, stop_reason=None)
            self.save()

    def save(self):
        atomic_json(self.checkpoint, self.state)

    def begin_generation(self):
        s, c = self.state, self.config
        if s['pending'] is not None:
            return
        if s['oracle_count'] >= c['budget']:
            return self.finish('scoring_budget_exhausted')
        if s['next_proposal'] >= c['max_proposals']:
            return self.finish('proposal_cap_exhausted')
        restore_rng(s['rng'])
        if not s['initialized']:
            pending = dict(origin='initial', generation=0, cursor=0,
                           count=len(self.pool['initial_population']), proposals=[], mating_pool=[])
        else:
            if len(s['population']) < 2:
                return self.finish('insufficient_surviving_population')
            # Same shifted-score roulette selection as DOCKSTRING maximization,
            # with -objective as fitness. Uniform is defined for the all-zero case.
            fitness = np.array([-s['cache'][identity]['objective'] for identity in s['population']])
            weights = fitness - min(0.0, float(fitness.min()))
            probabilities = weights / weights.sum() if weights.sum() > 0 else np.full(len(weights), 1/len(weights))
            mating = np.random.choice(s['population'], p=probabilities, size=c['population_size'], replace=True).tolist()
            pending = dict(origin='evolved', generation=s['generation']+1, cursor=0,
                           count=c['offspring_size'], proposals=[], mating_pool=mating)
        s['pending'], s['rng'] = pending, rng_state()
        self.save()

    def finish(self, reason):
        self.state.update(completed=True, stop_reason=reason, pending=None)
        self.save()

    def propose(self):
        s, pending = self.state, self.state['pending']
        index = s['next_proposal']
        ident = f'GraphGA__R10_p{self.pair:03d}_q{index:06d}'
        directory = self.directory / 'proposals' / f'q{index:06d}'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'proposal.json'
        restore_rng(s['rng'])
        if path.exists():
            proposal = read_json(path)
            if (proposal['fingerprint'] != self.fingerprint or proposal['rng_before'] != s['rng']
                    or proposal['candidate_id'] != ident or proposal['generation'] != pending['generation']):
                raise RuntimeError('Committed proposal is incompatible with checkpoint')
            for filename, expected in proposal.get('artifacts', {}).items():
                if sha256(directory / filename) != expected:
                    raise RuntimeError('Committed raw proposal artifact is corrupt')
            restore_rng(proposal['rng_after'])
        else:
            proposal = dict(fingerprint=self.fingerprint, candidate_id=ident, pair_index=self.pair,
                            pair_id=self.pair_id, candidate_index=index, proposal_index=index,
                            generation=pending['generation'], origin=pending['origin'],
                            parents=[], rng_before=s['rng'])
            try:
                if pending['origin'] == 'initial':
                    pool_index = self.pool['initial_population'][pending['cursor']]
                    entry = self.pool['entries'][pool_index]
                    proposal['pool_index'] = pool_index
                    smiles = entry['smiles']
                    molecule = Chem.MolFromSmiles(smiles)
                    (directory / 'raw_proposal.rdkit.bin').write_bytes(molecule.ToBinary())
                    extra = {'operator': 'fixed uniform initial pool'}
                else:
                    parents = [random.choice(pending['mating_pool']) for _ in range(2)]
                    proposal['parents'] = [dict(identity=i, candidate_id=s['cache'][i]['candidate_id']) for i in parents]
                    smiles, extra = self.operators.reproduce(*parents, self.config['mutation_rate'], directory)
                proposal['operator_details'] = extra
                if smiles is None:
                    proposal.update(status='invalid', decision='operator_rejected', failure_reason='official_operator_returned_none')
                else:
                    proposal.update(prepare_preserving_rng(smiles, self.prepare))
                    if proposal['status'] != 'prepared':
                        proposal['decision'] = 'invalid_identity'
                    else:
                        identity = proposal['canonical_isomeric_smiles']
                        # Cache is keyed by the single retained identity.
                        proposal['initial_pool_member'] = proposal['canonical_connectivity'] in self.seed_connectivities
                        if identity in s['cache']:
                            proposal.update(decision='duplicate', duplicate_of=s['cache'][identity]['candidate_id'],
                                            oracle_index=s['cache'][identity]['oracle_index'])
                        else:
                            if s['oracle_count'] >= self.config['budget']:
                                raise RuntimeError('Internal budget reservation overflow')
                            proposal.update(decision='new_identity', oracle_index=s['oracle_count'])
            except (ValueError, IndexError) as error:
                proposal.update(status='invalid', decision='operator_error', failure_reason=f'{type(error).__name__}: {error}')
            proposal['rng_after'] = rng_state()
            proposal['artifacts'] = {p.name: sha256(p) for p in sorted(directory.glob('*.bin'))}
            atomic_json(path, proposal)
            # A crash here is recovered by reading this proposal, never rerunning
            # the committed operator or drawing another random candidate.
            if self.after_proposal_commit:
                self.after_proposal_commit(proposal)
        if proposal['decision'] == 'new_identity':
            identity = proposal['canonical_isomeric_smiles']
            if identity in s['cache'] or proposal['oracle_index'] != s['oracle_count']:
                raise RuntimeError('Budget reservation cannot be replayed consistently')
            s['cache'][identity] = dict(candidate_id=ident, oracle_index=proposal['oracle_index'],
                                        proposal_path=str(path.relative_to(self.directory)).replace('\\', '/'),
                                        proposal_sha256=sha256(path), status='pending', objective=None)
            s['oracle_count'] += 1
        pending['proposals'].append(index)
        pending['cursor'] += 1
        s['next_proposal'] += 1
        s['rng'] = proposal['rng_after']
        self.save()

    def score_generation(self):
        s, pending = self.state, self.state['pending']
        rows, missing, completed = [], [], {}
        for index in pending['proposals']:
            proposal_path = self.directory / 'proposals' / f'q{index:06d}' / 'proposal.json'
            row = read_json(proposal_path)
            if row['decision'] != 'new_identity':
                continue
            entry = s['cache'][row['canonical_isomeric_smiles']]
            if sha256(proposal_path) != entry['proposal_sha256']:
                raise RuntimeError('Frozen proposal changed before scoring')
            rows.append(row)
            saved = proposal_path.parent / 'score.json'
            if saved.exists():
                receipt = read_json(saved)
                if receipt['proposal_sha256'] != entry['proposal_sha256'] or receipt['fingerprint'] != self.fingerprint:
                    raise RuntimeError('Score belongs to a different proposal')
                verify_score_receipt(receipt['result'])
                completed[row['candidate_id']] = receipt['result']
            else:
                missing.append(row)
        if missing:
            before = rng_state()
            try:
                results = self.scorer.score_many(missing, workers=self.workers)
            finally:
                restore_rng(before)
            if len(results) != len(missing):
                raise RuntimeError('Scorer did not return one outcome per charged identity')
            for row, result in zip(missing, results):
                if result.get('candidate_id', row['candidate_id']) != row['candidate_id']:
                    raise RuntimeError('Scorer changed candidate ordering')
                verify_score_receipt(result)
                path = self.directory / 'proposals' / f"q{row['candidate_index']:06d}" / 'score.json'
                atomic_json(path, dict(fingerprint=self.fingerprint, proposal_sha256=sha256(path.parent/'proposal.json'), result=result))
                completed[row['candidate_id']] = result
        for row in rows:
            result = completed[row['candidate_id']]
            objective = result.get('objective')
            if result['status'] == 'scored':
                if not isinstance(objective, (float, int)) or not math.isfinite(objective):
                    raise RuntimeError('Successful score has no finite objective')
                expected = max(result['VinaA'], result['VinaB']) + 10*(1-result['QED'])
                if not math.isclose(objective, expected, rel_tol=1e-12, abs_tol=1e-12):
                    raise RuntimeError('Scorer objective differs from frozen dual-target objective')
            elif objective is not None:
                raise RuntimeError('Failed score must not have a selectable objective')
            score_path = self.directory / 'proposals' / f"q{row['candidate_index']:06d}" / 'score.json'
            s['cache'][row['canonical_isomeric_smiles']].update(status=result['status'], objective=objective,
                                                              score_sha256=sha256(score_path))
        # Deterministic elitist selection; no set iteration or completion-order ties.
        eligible = [i for i, r in s['cache'].items() if r['status'] == 'scored']
        eligible.sort(key=lambda i: (s['cache'][i]['objective'], i, s['cache'][i]['oracle_index']))
        s['population'] = eligible[:self.config['population_size']]
        s['history'].append(dict(generation=pending['generation'], proposal_indices=pending['proposals'],
                                 population=s['population'], oracle_count=s['oracle_count']))
        s['generation'], s['initialized'], s['pending'] = pending['generation'], True, None
        self.save()

    def run(self):
        while not self.state['completed']:
            self.begin_generation()
            if self.state['completed']:
                break
            pending = self.state['pending']
            while (pending['cursor'] < pending['count']
                   and self.state['oracle_count'] < self.config['budget']
                   and self.state['next_proposal'] < self.config['max_proposals']):
                self.propose()
            self.score_generation()
        selected = self.select()
        immutable_json(self.directory / 'selected.json', selected)
        return selected

    def select(self):
        candidates = []
        for identity, entry in self.state['cache'].items():
            if entry['status'] != 'scored':
                continue
            path = self.directory / entry['proposal_path']
            if sha256(path) != entry['proposal_sha256']:
                raise RuntimeError('Frozen proposal changed after scoring')
            row = read_json(path)
            if row['origin'] != 'evolved' or row['canonical_connectivity'] in self.seed_connectivities:
                continue
            if sha256(path.parent / 'score.json') != entry['score_sha256']:
                raise RuntimeError('Committed search score changed after scoring')
            result = read_json(path.parent / 'score.json')['result']
            receipt = verify_score_receipt(result)
            candidates.append(dict(row, search_objective=entry['objective'],
                                   search_receipt_path=os.path.relpath(receipt,self.directory.parent).replace('\\','/'),
                                   search_receipt_sha256=result['receipt_sha256'],
                                   selected_origin='offspring', new_vs_seed=True, initial_pool_member=False))
        candidates.sort(key=lambda r: (r['search_objective'], r['canonical_isomeric_smiles'], r['oracle_index']))
        selected = candidates[:self.config['final_size']]
        for slot, row in enumerate(selected):
            row['slot_index'] = slot
        return dict(pair_index=self.pair, pair_id=self.pair_id, candidates=selected,
                    requested_slots=self.config['final_size'], missing_slots=self.config['final_size']-len(selected),
                    search_oracle_count=self.state['oracle_count'], raw_proposal_count=self.state['next_proposal'],
                    stop_reason=self.state['stop_reason'])


def manifest_pairs(manifest):
    if 'pairs' in manifest:
        pairs = [(int(p['pair_index']), str(p.get('pair_id', f"p{int(p['pair_index']):03d}"))) for p in manifest['pairs']]
    else:
        pairs = sorted({(int(t.get('pair_index', t.get('pair'))), str(t.get('pair_id', f"p{int(t.get('pair_index', t.get('pair'))):03d}")))
                        for t in manifest['tasks'] if t.get('dataset', t.get('cohort', 'R10')) == 'R10'})
    if len(pairs) != 10 or {p for p, _ in pairs} != set(range(10)):
        raise ValueError('Expected all ten DP-E target pairs')
    return sorted(pairs)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-manifest', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path,
                        help='Frozen search budget, population, operator, cap and seeds configuration')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--seed-pool', type=Path, default=root/'vendor/jensen/ZINC_first_1000.smi')
    parser.add_argument('--vendor-root', type=Path, default=root/'vendor/dockstring/src')
    args = parser.parse_args()
    if not 1 <= args.workers <= 30:
        parser.error('workers must be between 1 and 30')
    config = read_json(args.config)
    if 'top_k' in config:
        config['final_size'] = config.pop('top_k')
    if set(config) != set(DEFAULTS):
        parser.error('Config must contain exactly the documented budget/population/operator/cap/seed fields')
    for key, default in DEFAULTS.items():
        if type(config[key]) is not type(default):
            parser.error(f'Unexpected config type: {key}')
    if (not 1 <= config['population_size'] <= config['budget'] or config['offspring_size'] < 1
            or config['max_proposals'] < config['population_size'] or not 0 <= config['mutation_rate'] <= 1
            or not 1 <= config['final_size'] <= 32):
        parser.error('Invalid fixed search budget/configuration')
    from scoring_adapter import prepare_identity, DualTargetScorer
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    operators = OfficialOperators(args.vendor_root)
    pool_path = output/'initial_pool.json'
    pool = build_initial_pool(args.seed_pool, pool_path, prepare_identity, config)
    manifest = read_json(args.evaluation_manifest)
    pairs = manifest_pairs(manifest)
    protocol = dict(schema_version=1, protocol_id=PROTOCOL, identity_seed_namespace=IDENTITY_SEED_NAMESPACE,
                    config=config, config_file_sha256=sha256(args.config),
                    evaluation_manifest_sha256=sha256(args.evaluation_manifest), initial_pool_sha256=sha256(pool_path),
                    source_sha256={'driver':sha256(__file__), 'scoring_adapter':sha256(Path(__file__).with_name('scoring_adapter.py')),
                                   **{name:sha256(OPERATOR_ROOT/name) for name in OPERATOR_FILES}}, dependencies={'rdkit':rdBase.rdkitVersion,'numpy':np.__version__},
                    objective='min(max(VinaA,VinaB)+10*(1-QED))',
                    chemistry_prior=dict(min_num_atoms=5, mean_num_atoms=40., std_num_atoms=10.,
                                         rings='upstream ring_OK: no rings >6; no small-ring double bonds or ring allenes'),
                    budget='unique retained identities submitted to score; initialization and score failures charged',
                    selection='only evolved identities with connectivity absent from complete 1000-entry seed pool')
    immutable_json(output/'protocol.json', protocol)
    fingerprint = digest(protocol)
    lock = output/'.driver.lock'
    fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd, json.dumps({'pid':os.getpid(),'fingerprint':fingerprint}).encode()); os.close(fd)
    scorer = None
    try:
        scorer = DualTargetScorer(args.evaluation_manifest.resolve(), output/'oracle', check_runtime=True)
        results = []
        for pair, pair_id in pairs:
            search = Search(output/f'R10_p{pair:03d}', pair, pair_id, pool, config, scorer, prepare_identity,
                            operators, fingerprint, workers=args.workers)
            results.append(search.run())
            print(json.dumps({k:v for k,v in results[-1].items() if k!='candidates'}), flush=True)
        selection = dict(schema_version=1, model='Graph-GA', protocol_id=PROTOCOL,
                         protocol_sha256=sha256(output/'protocol.json'),
                         initial_pool_manifest_path='initial_pool.json', initial_pool_manifest_sha256=sha256(pool_path),
                         pairs=results)
        immutable_json(output/'selection.json', selection)
    finally:
        if scorer is not None:
            scorer.close()
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
