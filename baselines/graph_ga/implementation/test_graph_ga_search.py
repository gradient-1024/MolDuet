"""No Dock/GPU calls: real chemistry/operators and fault-injected transactions."""
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
from rdkit import Chem

import graph_ga_search as g
from scoring_adapter import prepare_identity


class FakeOperators:
    choices = [None, 'CCCCCC', 'CCCCCCF', 'CCCCCCCC', 'CCCCCCCN', 'CCCCCCCO',
               'CCCCCCCS', 'CCCCCCCF', 'CCCCCCCCl', 'CC(C)CCCCC', 'CCOC(C)CCC']
    def __init__(self, constant=None):
        self.calls = 0
        self.constant = constant

    def reproduce(self, a, b, rate, directory):
        self.calls += 1
        # Exercise both RNG streams used by the real vendor operators.
        index = (random.randrange(len(self.choices)) + int(np.random.randint(0, len(self.choices)))) % len(self.choices)
        value = self.constant if self.constant is not None else self.choices[index]
        return value, {'fake_test_operator': True, 'parents': [a,b], 'index': index}


class FakeScorer:
    def __init__(self, directory, interrupt_after=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.actual_calls = []
        self.interrupt_after = interrupt_after

    def score_many(self, records, workers):
        output = []
        for row in records:
            path = self.directory / (row['candidate_id']+'.json')
            if path.exists():
                result = g.read_json(path)
            else:
                # Intentionally disturb global RNG: the driver must protect it.
                random.random(); np.random.rand()
                self.actual_calls.append(row['canonical_isomeric_smiles'])
                value = int(hashlib.sha256(row['canonical_isomeric_smiles'].encode()).hexdigest()[:4],16)
                a, b = -5-(value%40)/10, -5-(value%40)/10+0.25
                failed = row['oracle_index'] == 4
                result = dict(candidate_id=row['candidate_id'],status='failed' if failed else 'scored',
                              canonical_isomeric_smiles=row['canonical_isomeric_smiles'],
                              VinaA=a,VinaB=b,QED=0.8,objective=None if failed else b+2,
                              artifacts={},request_sha256=g.digest(row))
                g.atomic_json(path, result)
                if self.interrupt_after and len(self.actual_calls) == self.interrupt_after:
                    self.interrupt_after = None
                    raise InterruptedError('synthetic interruption after oracle receipt')
            output.append(dict(result,receipt_path=str(path.resolve()),receipt_sha256=g.sha256(path)))
        return output


class SearchTransactionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = dict(g.DEFAULTS, budget=8, population_size=3, offspring_size=4,
                           final_size=3, max_proposals=200)
        self.pool = dict(entries=[], initial_population=[0,1,2])
        for index, smiles in enumerate(['CCCCCC','CCCCCCO','CCCCCCCl','CCCCCCF']):
            self.pool['entries'].append(dict(g.prepare_preserving_rng(smiles, prepare_identity), pool_index=index))

    def tearDown(self):
        self.temp.cleanup()

    def engine(self, name, scorer=None, operators=None, callback=None, config=None):
        scorer = scorer or FakeScorer(self.root/name/'oracle')
        operators = operators or FakeOperators()
        search = g.Search(self.root/name/'pair',0,'test_pair',self.pool,config or self.config,
                          scorer,prepare_identity,operators,'test-only-fingerprint',workers=2,
                          after_proposal_commit=callback)
        return search, scorer, operators

    def proposals(self, name):
        return [g.read_json(p) for p in sorted((self.root/name/'pair/proposals').glob('*/proposal.json'))]

    def test_budget_initialization_failures_and_final_remainder(self):
        search, scorer, _ = self.engine('one')
        selected = search.run()
        self.assertEqual(search.state['oracle_count'], 8)
        self.assertEqual(len(scorer.actual_calls), 8)
        self.assertEqual(len(set(scorer.actual_calls)), 8)
        self.assertEqual(search.state['history'][0]['oracle_count'], 3)
        new = [p for p in self.proposals('one') if p['decision']=='new_identity']
        self.assertEqual([p['oracle_index'] for p in new], list(range(8)))
        self.assertTrue(any(r['status']=='failed' for r in search.state['cache'].values()))
        self.assertEqual(selected['stop_reason'],'scoring_budget_exhausted')
        self.assertLessEqual(len(selected['candidates']),3)
        self.assertTrue(all(c['origin']=='evolved' and not c['initial_pool_member'] for c in selected['candidates']))
        self.assertNotIn('CCCCCCF', [c['canonical_connectivity'] for c in selected['candidates']])

    def test_committed_proposal_resume_does_not_call_operator_again(self):
        full, _, full_ops = self.engine('full')
        full.run()
        fired = []
        def crash(row):
            if row['candidate_index']==3 and not fired:
                fired.append(True)
                raise InterruptedError('after proposal commit before checkpoint')
        split, scorer, operators = self.engine('split', callback=crash)
        with self.assertRaises(InterruptedError): split.run()
        resumed, _, _ = self.engine('split', scorer=scorer,operators=operators)
        resumed.run()
        self.assertEqual(self.proposals('full'), self.proposals('split'))
        self.assertEqual(full_ops.calls, operators.calls)
        self.assertEqual(full.state['rng'], resumed.state['rng'])
        self.assertEqual(full.state['population'], resumed.state['population'])

    def test_interrupted_oracle_uses_same_candidates_and_receipts(self):
        full, _, _ = self.engine('full')
        full.run()
        scorer = FakeScorer(self.root/'split/oracle',interrupt_after=2)
        split, _, operators = self.engine('split',scorer=scorer)
        with self.assertRaises(InterruptedError): split.run()
        resumed, _, _ = self.engine('split',scorer=scorer,operators=operators)
        resumed.run()
        self.assertEqual(self.proposals('full'),self.proposals('split'))
        self.assertEqual(len(scorer.actual_calls), self.config['budget'])
        self.assertEqual(len(set(scorer.actual_calls)), self.config['budget'])

    def test_duplicate_only_search_stops_at_cap_without_budget_inflation(self):
        config = dict(self.config,max_proposals=12)
        search, scorer, _ = self.engine('cap',operators=FakeOperators('CCCCCC'),config=config)
        result = search.run()
        self.assertEqual(result['stop_reason'],'proposal_cap_exhausted')
        self.assertEqual(result['search_oracle_count'],3)
        self.assertEqual(result['raw_proposal_count'],12)
        self.assertEqual(result['missing_slots'],3)
        self.assertEqual(len(scorer.actual_calls),3)
        self.assertTrue(all(p['decision']=='duplicate' for p in self.proposals('cap')[3:]))

    def test_changed_config_and_raw_artifact_are_rejected_on_resume(self):
        search, scorer, ops = self.engine('one')
        search.run()
        with self.assertRaisesRegex(RuntimeError,'different frozen protocol'):
            self.engine('one',config=dict(self.config,budget=9))
        # Filesystem enumeration order differs between Windows and Linux.
        # Select a scored proposal actually used by final selection, not an
        # arbitrary rejected/failed proposal that does not affect selection.
        entry = next(v for v in search.state['cache'].values() if v['status']=='scored')
        path = search.directory / entry['proposal_path']
        value=g.read_json(path);value['smiles']='tampered';g.atomic_json(path,value)
        resumed, _, _ = self.engine('one',scorer=scorer,operators=ops)
        with self.assertRaisesRegex(RuntimeError,'proposal changed'):
            resumed.run()

    def test_cached_oracle_receipt_tampering_blocks_resume_before_fitness(self):
        search, scorer, ops = self.engine('one')
        original=g.atomic_json
        def crash_after_score(path,value):
            original(path,value)
            if Path(path).name=='score.json':
                raise InterruptedError('after committed score before fitness')
        with mock.patch.object(g,'atomic_json',side_effect=crash_after_score):
            with self.assertRaises(InterruptedError): search.run()
        cached=next((self.root/'one/pair/proposals').glob('*/score.json'))
        receipt=Path(g.read_json(cached)['result']['receipt_path'])
        value=g.read_json(receipt);value['objective']+=1;g.atomic_json(receipt,value)
        resumed,_,_=self.engine('one',scorer=scorer,operators=ops)
        with self.assertRaisesRegex(RuntimeError,'receipt digest'):
            resumed.run()
        self.assertFalse(resumed.state['initialized'])


class ScientificInputTests(unittest.TestCase):
    def test_single_stereo_identity_is_graph_stable_and_preserves_defined_stereo(self):
        first=g.prepare_preserving_rng('CC(F)CC',prepare_identity)
        second=g.prepare_preserving_rng('CCC(F)C',prepare_identity)
        self.assertEqual(first['identity_seed'],second['identity_seed'])
        self.assertEqual(first['canonical_isomeric_smiles'],second['canonical_isomeric_smiles'])
        self.assertEqual(first['status'],'prepared')
        self.assertFalse(any(str(x.specified)!='Specified' for x in Chem.FindPotentialStereo(Chem.MolFromSmiles(first['canonical_isomeric_smiles']))))
        defined=g.prepare_preserving_rng('C[C@H](F)CC',prepare_identity)
        self.assertEqual(defined['canonical_isomeric_smiles'],Chem.MolToSmiles(Chem.MolFromSmiles('C[C@H](F)CC'),isomericSmiles=True))

    def test_pinned_real_pool_and_official_operators_are_usable(self):
        project=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            config=dict(g.DEFAULTS,population_size=128)
            a=g.build_initial_pool(project/'vendor/jensen/ZINC_first_1000.smi',Path(directory)/'a.json',prepare_identity,config)
            b=g.build_initial_pool(project/'vendor/jensen/ZINC_first_1000.smi',Path(directory)/'b.json',prepare_identity,config)
            self.assertEqual(a,b)
            self.assertEqual(len(a['entries']),1000)
            self.assertEqual(len(set(a['initial_population'])),128)
            ops=g.OfficialOperators(project/'vendor/dockstring/src')
            random.seed(1234);np.random.seed(1234)
            children=[]
            for index in range(20):
                out=Path(directory)/str(index);out.mkdir()
                child,_=ops.reproduce('CCCCCC','CCCOCCC',0.01,out)
                if child is not None: children.append(child)
            self.assertTrue(children,'Real operator must not silently reject every crossover')
            self.assertTrue(all(Chem.MolFromSmiles(x) is not None for x in children))


if __name__=='__main__':
    unittest.main()
