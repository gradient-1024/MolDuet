"""Extend frozen module1_v2 C98 to Test DP-M; no model sampling or docking."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import argparse, csv, json, math, random, datetime, shutil, sys, os

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''


ROOT = OLD = None
VERSION = 'test_a_v1'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def csvwrite(path, rows):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def stat(path):
    s = Path(path).stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)

@lru_cache(maxsize=4)
def load_input(pair_id):
    return torch.load(OLD/'native_input_preflight/pairs'/pair_id/'input.pt',
                      map_location='cpu', weights_only=True)

def equal(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a,b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a == b

def assemble(branches, centers, atom_count):
    # Same zero-padding contract as native MolBuilder.extract_pocket_from_complex.
    sizes = [int(b['mask'].sum()) for b in branches]
    padded = max(sizes)
    out = []
    for b,n in zip(branches,sizes):
        assert bool(b['mask'][0,:n].all()) and not bool(b['mask'][0,n:].any())
        fresh = {}
        for key,value in b.items():
            if key == 'bonds':
                fresh[key] = value.new_zeros((1,padded,padded,value.shape[-1]))
                fresh[key][:,:n,:n] = value[:,:n,:n]
            else:
                fresh[key] = value.new_zeros((1,padded,*value.shape[2:]))
                fresh[key][:,:n] = value[:,:n]
        out.append(fresh)
    return dict(pockets=out, centers=[x.clone() for x in centers], atom_count=atom_count,
                dataset_version=VERSION)

def main():
    global ROOT, OLD, torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='Frozen module1_v2 construction inputs')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    OLD=args.source.resolve();ROOT=args.output.resolve()
    if not OLD.is_dir():raise FileNotFoundError(OLD)
    ROOT.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(1)
    assert not (ROOT/'TEST_SET_A.json').exists(), 'Use a new output root; never overwrite a delivered set.'
    paths = [OLD/p for p in ['test_sets/C_VIEW.json','test_sets/PAIR_UNSEEN_256.json',
        'test_sets/ALL_ELIGIBLE_DDF_CONDITIONS.json','reference/CANDIDATE_CHEMISTRY_AUDIT.json',
        'reference/TRAINING_SCOPE_INDEX.json','structure_qc/endpoint_qc.json',
        'protocol_review/sequence_clusters/SEQUENCE_CLUSTER_AUDIT.json',
        'test_sets/ENDPOINT_MANIFEST.json','test_sets/ENDPOINT_REFERENCE_CATALOG.csv',
        'PREREGISTERED_PROTOCOL.md','scripts/build_test_sets.py']]
    c = read(paths[0]); allp = read(paths[1]); pool = read(paths[2])
    chem = {r['endpoint_id']:r for r in read(paths[3])['rows']}
    scope = read(paths[4]); qc = {r['endpoint_id']:r for r in read(paths[5])['endpoints']}
    clusters = read(paths[6])['target_labels']
    assert len(c)==98 and all(p['views']['C'] for p in c)
    rng=random.Random(20260922)
    ranks={p['candidate_id']:rng.random() for p in sorted(pool,key=lambda p:p['candidate_id'])}
    selected=list(c); used={tuple(p['targets']) for p in c}
    tc=Counter(t for p in c for t in p['targets'])
    cc=Counter(t for p in c for t in p['sequence_cluster_components'])
    lc=Counter(chem[e]['chemistry']['neutral_parent_nonstereo'] for p in c for e in p['endpoints'])
    selection=[]
    while len(selected)<100:
        candidates=[p for p in pool if p['views']['C'] and tuple(p['targets']) not in used]
        def priority(p):
            return (sum(tc[t]==0 for t in p['targets']),sum(cc[t]==0 for t in p['sequence_cluster_components']),
                -sum(tc[t] for t in p['targets']),
                -sum(lc[chem[e]['chemistry']['neutral_parent_nonstereo']] for e in p['endpoints']),ranks[p['candidate_id']])
        p=max(candidates,key=priority)
        selection.append(dict(candidate_id=p['candidate_id'],priority=list(priority(p)),
                              available_conditions=len(candidates),available_pairs=len({tuple(x['targets']) for x in candidates})))
        selected.append(p);used.add(tuple(p['targets']));tc.update(p['targets']);cc.update(p['sequence_cluster_components'])
        lc.update(chem[e]['chemistry']['neutral_parent_nonstereo'] for e in p['endpoints'])
    assert [p['candidate_id'] for p in selected[98:]]==[4405,224]
    endpoint_ids=sorted({e for p in selected for e in p['endpoints']})
    bank={}
    for p in allp:
        for k,e in enumerate(p['endpoints']):
            bank.setdefault(e,dict(endpoint_id=e,source_pair_id=p['pair_id'],source_branch_index=k,
                input_pt=str(OLD/'native_input_preflight/pairs'/p['pair_id']/'input.pt')))
    # Every source is pre-existing and audited; no preprocessing, repair, or noise is introduced.
    for e in endpoint_ids:
        paths += [Path(qc[e][k]) for k in ['source_pdb','source_sdf']]
        paths += [Path(qc[e]['pocket']['pdb_file']),OLD/'native_input_preflight/endpoints'/e/'ENDPOINT_PREFLIGHT.json']
    input_ids={p['pair_id'] for p in c}|{bank[e]['source_pair_id'] for p in selected[98:] for e in p['endpoints']}
    paths += [OLD/'native_input_preflight/pairs'/pid/'input.pt' for pid in sorted(input_ids)]
    paths += [OLD/'native_input_preflight/pairs'/pid/'PAIR_PREFLIGHT.json' for pid in sorted(input_ids)]
    protected=sorted(set(paths)); before={str(p):stat(p) for p in protected}
    write(ROOT/'SOURCE_STAT_BEFORE.json', before)
    with (OLD/'test_sets/ENDPOINT_REFERENCE_CATALOG.csv').open(encoding='utf-8-sig',newline='') as f:
        catalog={r['endpoint_id']:r for r in csv.DictReader(f)}
    initial=Path('E:/codex_task_data/dual_target_eval_plan_20260922/INITIAL_128_PER_MODEL.csv')
    with initial.open(encoding='utf-8-sig',newline='') as f:
        pilot_pairs={r['pair_id'] for r in csv.DictReader(f)}
    rows=[]; native_index=[]; flat=[]; provenance=[]
    for i,source in enumerate(selected,1):
        pid=f'TEST_A{i:03d}'
        original=source.get('pair_id')
        row={k:v for k,v in source.items() if k not in ('pair_id','dataset_version','samples_total','deep_sampling')}
        row.update(dataset_version=VERSION,pair_id=pid,source_dataset_version='module1_v2',
                   source_pair_id=original,selection_role='retained_C98' if i<=98 else 'added_C2',
                   atom_count=math.ceil(sum(chem[e]['chemistry']['heavy_atoms'] for e in source['endpoints'])/2),
                   cluster_unseen_sides=[clusters[t]['global_plus_local_guard']['cluster_unseen'] for t in source['targets']],
                   input_pt=f'native_inputs/{pid}/input.pt',
                   source_initial128_pair_exposure=original in pilot_pairs if original else False,
                   historical_exposure_note='Inherited set has prior experimental exposure; not a new blind test. Full historical exposure was not re-audited.',
                   samples_per_pair=None,execution_status='dataset_constructed_no_new_generation')
        if original:
            prior=load_input(original)
            reconstructed=assemble(prior['pockets'],prior['centers'],row['atom_count'])
            assert equal(reconstructed['pockets'],prior['pockets']) and equal(reconstructed['centers'],prior['centers'])
            payload={**prior,'dataset_version':VERSION}
            sources=[dict(endpoint_id=e,source_pair_id=original,source_branch_index=k,
                input_pt=str(OLD/'native_input_preflight/pairs'/original/'input.pt')) for k,e in enumerate(row['endpoints'])]
            method='reuse_original_pair_tensors'
        else:
            sources=[bank[e] for e in row['endpoints']]
            source_inputs=[load_input(s['source_pair_id']) for s in sources]
            payload=assemble([v['pockets'][s['source_branch_index']] for v,s in zip(source_inputs,sources)],
                             [v['centers'][s['source_branch_index']] for v,s in zip(source_inputs,sources)],row['atom_count'])
            method='assemble_verified_endpoint_tensors'
        dest=ROOT/'native_inputs'/pid;dest.mkdir(parents=True,exist_ok=False)
        torch.save(payload,dest/'input.pt')
        assert equal(payload,torch.load(dest/'input.pt',map_location='cpu',weights_only=True))
        pr=dict(pair_id=pid,dataset_version=VERSION,source_dataset_version='module1_v2',method=method,
                source_pair_id=original,source_branches=sources,atom_count=row['atom_count'],
                padded_atoms=payload['pockets'][0]['mask'].shape[1],
                no_model_or_generation=True,old_pair_reassembly_bitwise_verified=bool(original))
        write(dest/'PROVENANCE.json',pr);provenance.append(pr)
        rows.append(row)
        flat.append(dict(pair_id=pid,source_pair_id=original or '',candidate_id=row['candidate_id'],
            selection_role=row['selection_role'],target_A=row['targets'][0],target_B=row['targets'][1],
            gene_A=catalog[row['endpoints'][0]]['gene'],gene_B=catalog[row['endpoints'][1]]['gene'],
            endpoint_A=row['endpoints'][0],endpoint_B=row['endpoints'][1],
            cluster_unseen_A=row['cluster_unseen_sides'][0],cluster_unseen_B=row['cluster_unseen_sides'][1],
            P=row['views']['P'],T=row['views']['T'],C=row['views']['C'],L=row['views']['L'],
            flowr_atom_count=row['atom_count'],initial128_pair_exposure=row['source_initial128_pair_exposure'],
            input_pt=row['input_pt'],dataset_version=VERSION))
        native_index.append(dict(dataset_version=VERSION,pair_id=pid,input_pt_relative=row['input_pt'],
            input_pt_local=str(dest/'input.pt'),source_pair_id=original or '',
            assembly_method=method,remote_deployment_status='not_deployed_this_task'))
        if i%20==0: print(json.dumps(dict(assembled=i,total=100)),flush=True)
    manifests={x['endpoint_id']:x for x in read(OLD/'test_sets/ENDPOINT_MANIFEST.json')}
    epout=[];catalogout=[]
    for e in endpoint_ids:
        targetdir=ROOT/'sources'/e;targetdir.mkdir(parents=True,exist_ok=False)
        source_files={'protein.pdb':qc[e]['source_pdb'],'ligand.sdf':qc[e]['source_sdf'],'pocket7.pdb':qc[e]['pocket']['pdb_file']}
        copied={}
        for name,path in source_files.items():
            out=targetdir/name;shutil.copyfile(path,out)
            assert out.read_bytes()==Path(path).read_bytes()
            copied[name]=str(out.relative_to(ROOT)).replace('\\','/')
        epout.append({**manifests[e],'test_a_source_files':copied})
        catalogout.append({**catalog[e],'test_a_protein':copied['protein.pdb'],
            'test_a_ligand':copied['ligand.sdf'],'test_a_pocket7':copied['pocket7.pdb']})
    targets={t for p in rows for t in p['targets']}
    summary=dict(dataset_version=VERSION,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        retained_C_pairs=98,added_C_pairs=2,pairs=100,targets=len(targets),reference_endpoints=len(endpoint_ids),
        reference_neutral_parents=len({chem[e]['chemistry']['neutral_parent_nonstereo'] for e in endpoint_ids}),
        reference_scaffolds=len({chem[e]['chemistry']['scaffold'] for e in endpoint_ids if chem[e]['chemistry']['scaffold']}),
        views={k:sum(p['views'][k] for p in rows) for k in ['P','T','C','L']},
        both_sides_cluster_unseen=sum(all(p['cluster_unseen_sides']) for p in rows),
        one_side_cluster_unseen=sum(sum(p['cluster_unseen_sides'])==1 for p in rows),
        initial128_exposed_pairs=sum(p['source_initial128_pair_exposure'] for p in rows),
        eligible_C_pool_pairs=len({tuple(p['targets']) for p in pool if p['views']['C']}),
        selection_seed=20260922,added_selection_steps=selection,
        added_pairs=flat[98:],native_inputs=100,retained_native_tensors_bitwise_equal=98,
        old_pair_reassembly_bitwise_verified=98,copied_source_files=3*len(endpoint_ids),
        new_downloads=0,new_training=0,new_generation=0,new_docking=0,
        samples_per_pair=None,remote_deployed=False,
        remote_query='One original-bridge read-only allocation query timed out; no remote command success or new resource action.',
        scientific_boundary='C is relative to known TRAIN sequence graph, not all pretraining; DDF conditions are not experimental dual-active references; historical test exposure is retained.')
    write(ROOT/'TEST_SET_A.json',rows);csvwrite(ROOT/'TEST_SET_A.csv',flat)
    write(ROOT/'ADDED_TWO.json',rows[98:]);write(ROOT/'ENDPOINT_MANIFEST.json',epout)
    csvwrite(ROOT/'ENDPOINT_REFERENCE_CATALOG.csv',catalogout);csvwrite(ROOT/'NATIVE_INPUT_INDEX.csv',native_index)
    write(ROOT/'INPUT_ASSEMBLY_PROVENANCE.json',provenance);write(ROOT/'BUILD_SUMMARY.json',summary)
    write(ROOT/'SEQUENCE_CLUSTER_LABELS.json',{t:clusters[t] for t in sorted(targets)})
    after={str(p):stat(p) for p in protected};assert after==before
    write(ROOT/'SOURCE_PRESERVATION.json',dict(passed=True,source_files=len(protected),source_stat_unchanged=True,
        source_stat_before='SOURCE_STAT_BEFORE.json',new_hash_or_SHA_generated=False))
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
