"""Authoritative benchmark grids and DHA population consistency checks."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate_policy(policy, release_tag=None):
    if policy['schema_version'] != 2:
        raise ValueError('Expected benchmark-policy schema 2')
    if release_tag is not None and policy['release'] != release_tag:
        raise ValueError('Benchmark policy and asset Release differ')
    if set(policy['models']) != set(policy['model_keys']):
        raise ValueError('Every generation setting needs one internal model key')
    if len(set(policy['model_keys'].values())) != len(policy['models']):
        raise ValueError('Internal model keys must be unique')
    generation = 0
    for panel in policy['panels']:
        p = policy[panel]
        if any(type(p[k]) is not int or p[k] <= 0 for k in
               ('pairs', 'attempts_per_pair', 'attempts_per_model', 'Attempt_DHA_denominator')):
            raise ValueError('Panel sizes and denominators must be positive integers')
        n = p['pairs'] * p['attempts_per_pair']
        if p['attempts_per_model'] != n or p['Attempt_DHA_denominator'] != n:
            raise ValueError(f'{panel}: Attempt-DHA must use every scheduled attempt')
        generation += n * len(policy['models'])
    auxiliary = 0
    for setting in policy['auxiliary'].values():
        n = sum(policy[p]['pairs'] * setting['final_slots_per_pair']
                for p in setting['panels'])
        if n != setting['final_slots']:
            raise ValueError('Auxiliary final-slot grid differs from its population')
        auxiliary += n
    if generation != policy['total_attempts'] or generation + auxiliary != policy['total_evaluation_slots']:
        raise ValueError('Evaluation totals differ from the scheduled grids')
    return policy


def load_policy():
    policy = json.loads((ROOT/'data/BENCHMARK_POLICY.json').read_text('utf-8'))
    release = json.loads((ROOT/'release_assets.json').read_text('utf-8'))['tag']
    return validate_policy(policy, release)


def scheduled_groups(policy):
    groups = {}
    for panel in policy['panels']:
        p = policy[panel]
        for model in policy['model_keys'].values():
            groups[panel, model] = (p['pairs'], p['attempts_per_pair'], policy['generation_population'])
    for setting in policy['auxiliary'].values():
        for panel in setting['panels']:
            groups[panel, setting['model_key']] = (
                policy[panel]['pairs'], setting['final_slots_per_pair'], setting['evaluation_population'])
    return groups


def validate_attempt_grid(rows, policy=None, *, require_all_groups=False):
    policy = load_policy() if policy is None else validate_policy(policy)
    expected = scheduled_groups(policy)
    groups = defaultdict(list)
    for row in rows:
        groups[row['dataset'], row['model']].append(row)
    if set(groups) - set(expected):
        raise ValueError('Unexpected method/panel group in evaluation input')
    if require_all_groups and set(groups) != set(expected):
        raise ValueError('Missing scheduled method/panel group')
    for key, group in groups.items():
        pairs, replicates, population = expected[key]
        grid = {(p, r) for p in range(pairs) for r in range(replicates)}
        if len(group) != len(grid) or {(r['pair'], r['replicate']) for r in group} != grid:
            raise ValueError(f'Incomplete or duplicated scheduled attempt grid: {key}')
        if any(r['evaluation_population'] != population for r in group):
            raise ValueError(f'Incorrect evaluation population: {key}')
    return policy
