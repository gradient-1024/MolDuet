"""Join chemical properties and native qualification by exact generation attempt.

No stereo filter is applied to the chemical or property-screen pools. A native
qualification uses a common, complete supported identity from both native sides.
"""
import collections
import math
import statistics

from native_metric_helpers import MODES
FIELDS = ['MW', 'logP', 'rotatable_bonds', 'SA_raw', 'QED', 'TPSA']
PROTOCOL = {
    'schema': 'molduet_native_chemistry_join_v1',
    'join': 'Exact attempt id; dataset/model/pair/replicate/chemical validity must agree.',
    'P': 'chemical_valid and MW <= 500 and logP <= 5 and rotatable_bonds <= 10 and SA_raw <= 6; inclusive thresholds; no stereo gate',
    'descriptor_source': 'chemistry properties field, original molecule branch A (single graph for single-conformation methods); no substitution with properties_fresh_3D',
    'Q': 'native_qualified: supported resolved common native identity AND eight native geometry checks',
    'J': 'Q AND raw_DHA in the same attempt',
    'QP_JP': 'Apply P to the same qualifying attempt before independent deduplication; not intersection of independently chosen representatives.',
    'property_pool_dedup': 'V/P use (target pair, constitutional connectivity); does not count confirmed stereoisomers.',
    'qualified_pool_dedup': 'Q/J/QP/JP use (target pair, common complete supported native identity).',
    'representative': 'Lowest replicate then id among attempts satisfying the full endpoint.',
    'scaffolds': 'Stereo-agnostic Bemis-Murcko scaffold keys supplied by chemical analysis, deduplicated across the entire dataset/model panel; [ACYCLIC] counts as one explicitly labelled acyclic bucket.',
    'pair_scaffold_count': 'Distinct (target pair, scaffold) pairs; separate from global scaffold count.',
    'target_pair_coverage': 'Number of target pairs with >= 1 passing attempt / scheduled pairs (100 DP-M, 10 DP-E).',
    'means': 'Arithmetic means over the stated pool: all passing attempts or pair-deduplicated representatives. Overall panel constitutional-unique properties remain in chemistry/summary.json.',
    'non_native': 'Q/J/QP/JP are not applicable to single-conformation methods; no invented paired-native endpoint.',
    'graph_ga': 'GraphGA pool is post-search-selected; rates are conditional on the selected evaluation set, not equal-budget de novo generation yield.',
    'uncertainty': 'These additional scaffold/property-count cells are descriptive. Native Q/J clustered confidence intervals are supplied in the core and parallel native summaries.'
}

def screened(r):
    if not r['chemical_valid']:
        return False
    p = r['properties']
    assert all(math.isfinite(p[k]) for k in FIELDS)
    return p['MW'] <= 500 and p['logP'] <= 5 and p['rotatable_bonds'] <= 10 and p['SA_raw'] <= 6

def means(rows):
    return {k: statistics.mean(r['properties'][k] for r in rows) if rows else None for k in FIELDS}

def summarize_pool(rows, all_rows, native_lookup=None):
    """Rows have already passed their entire endpoint, before deduplication."""
    n_pairs = 100 if all_rows[0]['dataset'] == 'A100' else 10
    representatives = {}
    for r in sorted(rows, key=lambda r: (r['pair'], r['replicate'], r['id'])):
        if native_lookup is None:
            identity = r['connectivity']
        else:
            n = native_lookup[r['id']]
            assert all(n['stereo_complete_sides']) and n['identity_sides'][0] == n['identity_sides'][1]
            identity = n['identity_sides'][0]
        representatives.setdefault((r['pair'], identity), r)
    rep = list(representatives.values())
    scaffolds = {r['scaffold'] for r in rows}
    pair_scaffolds = {(r['pair'], r['scaffold']) for r in rows}
    pairs = sorted({r['pair'] for r in rows})
    valid = sum(r['chemical_valid'] for r in all_rows)
    return dict(attempts_passing=len(rows), pair_deduplicated_count=len(rep),
        dedup_key='pair + complete common native identity' if native_lookup is not None else 'pair + constitutional connectivity',
        all_attempt_fraction=len(rows)/len(all_rows), conditional_chemical_fraction=len(rows)/valid if valid else None,
        pair_deduplicated_all_attempt_yield=len(rep)/len(all_rows),
        global_unique_connectivity=len({r['connectivity'] for r in rows}),
        panel_scaffold_count_including_acyclic=len(scaffolds),
        panel_nonempty_ring_scaffold_count=len(scaffolds-{'[ACYCLIC]'}),
        acyclic_bucket_present='[ACYCLIC]' in scaffolds,
        acyclic_attempts=sum(r['scaffold']=='[ACYCLIC]' for r in rows),
        pair_scaffold_count_including_acyclic=len(pair_scaffolds),
        covered_target_pairs=len(pairs), total_target_pairs=n_pairs, target_pair_coverage=len(pairs)/n_pairs,
        target_pair_ids=pairs, properties_attempt_weighted=means(rows),
        properties_pair_deduplicated=means(rep), representative_attempt_ids=[r['id'] for r in rep])

def qualified_chemistry(native_rows, chemistry_rows):
    ns={r['id']:r for r in native_rows};cs={r['id']:r for r in chemistry_rows}
    assert len(ns)==len(native_rows) and len(cs)==len(chemistry_rows)
    assert set(ns)<=set(cs), 'Native attempts missing from chemistry input.'
    for attempt,n in ns.items():
        c=cs[attempt]
        assert all(n[k]==c[k] for k in ['model','dataset','pair','replicate','chemical_valid']), attempt
        if n['chemical_valid']:
            assert c['connectivity'] and c['scaffold']
    flags=[];property_summaries=[];qualified_summaries=[]
    for ds,model in sorted({(r['dataset'],r['model']) for r in chemistry_rows}):
        rr=sorted([r for r in chemistry_rows if (r['dataset'],r['model'])==(ds,model)],key=lambda r:(r['pair'],r['replicate']))
        native_available=all(r['id'] in ns for r in rr)
        assert native_available or all(r['id'] not in ns for r in rr), 'Partly matched native group.'
        cohorts={r['cohort'] for r in rr};assert len(cohorts)==1
        base=dict(dataset=ds,model=model,cohort=next(iter(cohorts)),attempts=len(rr),chemical_valid=sum(r['chemical_valid'] for r in rr),native_qualification_applicable=native_available)
        vr=[r for r in rr if r['chemical_valid']];pr=[r for r in rr if screened(r)]
        property_summaries.append(dict(**base, V=summarize_pool(vr,rr),P=summarize_pool(pr,rr)))
        for c in rr:
            flags.append(dict(id=c['id'],dataset=ds,model=model,pair=c['pair'],replicate=c['replicate'],chemical_valid=c['chemical_valid'],P=screened(c),modes={} if native_available else None))
        byid={f['id']:f for f in flags if f['dataset']==ds and f['model']==model}
        if not native_available:continue
        for mode in MODES:
            pools={k:[] for k in ['Q','J','QP','JP']}
            for c in rr:
                z=ns[c['id']]['modes'][mode];p=screened(c)
                predicates=dict(Q=bool(z['native_qualified']),J=bool(z['JointHit']),QP=bool(z['native_qualified'] and p),JP=bool(z['JointHit'] and p))
                assert not predicates['J'] or predicates['Q']
                byid[c['id']]['modes'][mode]=predicates
                for k,v in predicates.items():
                    if v:pools[k].append(c)
            qualified_summaries.append(dict(**base,mode=mode,columns={k:summarize_pool(v,rr,ns) for k,v in pools.items()}))
    return property_summaries,qualified_summaries,flags,PROTOCOL
