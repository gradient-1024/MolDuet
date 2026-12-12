"""Postprocess explicit scientific native, pose and MMFF records.

This entry point never samples, docks or minimizes molecules. Native rows carry
independently computed stereo certificate states, both source identities and
completeness flags; affinity and eight geometry checks are separate inputs.
S/D/U is scoped to supported tetrahedral/EZ evidence, not all stereochemistry.
Unresolved identities never gate raw chemistry or raw affinity. MMFF94s local
relaxation-energy summaries are conditional on source/final label preservation.
"""
import argparse,collections,csv,json,math,pathlib,re
import numpy as np
from rdkit import Chem
from scipy.stats import spearmanr
from native_metric_helpers import (MODES,describe,proportion,ci_pairs,cluster_describe,identity_info)
from native_distance_geometry import PROTOCOL as DG_PROTOCOL, KEYS as DG_CHECKS
from native_receptor_geometry import PROTOCOL as RG_PROTOCOL, KEYS as RG_CHECKS
from native_torsion import PROTOCOL as TORSION_PROTOCOL
from dock_acceptance import accepted_dual_score, score_upper_bound

def read(path):
    return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))

def write(path,data):
    pathlib.Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8',newline='\n')

GEOMETRY_CHECKS=['bond_lengths','bond_angles','internal_steric_clash',
    'aromatic_ring_flatness','double_bond_flatness','protein-ligand_maximum_distance',
    'minimum_distance_to_protein','volume_overlap_with_protein']

def synchronize_affinity(inputs,affinity_rows):
    """Bind native endpoints to the current same-attempt affinity population."""
    if affinity_rows is None:
        raise ValueError('Explicit current affinity rows are required for native endpoints.')
    lookup={r['id']:r for r in affinity_rows}
    if len(lookup)!=len(affinity_rows):
        raise ValueError('Duplicate affinity attempt identifier')
    if len({r['id'] for r in inputs})!=len(inputs):
        raise ValueError('Duplicate native attempt identifier')
    rows=[];bound=score_upper_bound()
    for source in inputs:
        mid=source['id'];a=lookup.get(mid)
        if a is None:
            raise ValueError('Native attempt missing from affinity input: '+mid)
        if any(source[k]!=a[k] for k in ('dataset','model','pair','replicate','chemical_valid')):
            raise ValueError('Native and affinity populations differ: '+mid)
        scores=a['scores'];references=a['reference_scores']
        finite=lambda values:len(values)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in values)
        raw=finite(scores);raw_max=max(scores) if raw else None
        accepted=bool(a['chemical_valid'] and raw and accepted_dual_score(scores))
        if not a['reference_complete'] or not finite(references):
            raise ValueError('Native affinity references must be complete and finite: '+mid)
        hit=bool(accepted and all(s<t for s,t in zip(scores,references)))
        expected=dict(raw_dual_Dock=raw,raw_MaxVina=raw_max,dual_Dock=accepted,
                      MaxVina=raw_max if accepted else None,DHA=hit,score_upper_bound_kcal_mol=bound)
        if (any(a.get(k)!=v for k,v in expected.items()) or
                any(type(a[k]) is not bool for k in ('chemical_valid','raw_dual_Dock','dual_Dock','DHA'))):
            raise ValueError('Affinity row does not follow the current Dock acceptance rule: '+mid)
        rows.append(dict(source,raw_dual_Dock=raw,raw_MaxVina=raw_max,
                         dual_Dock=accepted,MaxVina=expected['MaxVina'],raw_DHA=hit,
                         score_upper_bound_kcal_mol=bound))
    return rows


def native_endpoints(inputs,geometry_records=None,affinity_rows=None):
    if geometry_records is None:
        raise ValueError('Explicit geometry records with distance-bound and planarity evidence are required.')
    inputs=synchronize_affinity(inputs,affinity_rows)
    rows=[]
    for source in inputs:
        r={**source,'modes':{}}
        valid=bool(r['chemical_valid']);identities=r['identity_sides'];complete=r['stereo_complete_sides']
        if geometry_records is not None:
            sides=geometry_records[r['id']]['sides']
            assert len(sides)==2
            if valid:
                for side in sides:
                    assert side['valid'] and set(GEOMETRY_CHECKS)<=set(side['geometry'])
                    assert 'geometry_evidence' in side, 'Missing per-group and per-unit planarity evidence.'
                    assert side['geometry_evidence']['protocol']=='absolute_plane_distance_and_explicit_potential_EZ_v1'
                    dg=side.get('distance_geometry_evidence',{})
                    assert dg.get('protocol')==DG_PROTOCOL, 'Missing uniform original-coordinate DG protocol; rebuild G01--G03.'
                    assert dg.get('rdkit')=='2024.03.4'
                    for check in DG_CHECKS:
                        if side['geometry'][check] is None:
                            assert dg.get('unavailable_reason'), 'Unknown DG outcome needs explicit reason.'
                        else:
                            assert dg['checks'][check]['passed'] is side['geometry'][check], 'Stale DG boolean differs from evidence.'
                    assert all(side['geometry'][k] is None or type(side['geometry'][k]) is bool for k in GEOMETRY_CHECKS)
                    rg=side.get('receptor_geometry_evidence',{})
                    assert rg.get('protocol')==RG_PROTOCOL, 'Missing receptor-coordinate geometry evidence.'
                    assert rg.get('rdkit')=='2024.03.4'
                    for check in RG_CHECKS:
                        evidence=rg.get('checks',{}).get(check,{})
                        assert 'passed' in evidence, 'Missing receptor check outcome.'
                        assert evidence['passed'] is side['geometry'][check], 'Receptor check differs from coordinate evidence.'
                        if evidence['passed'] is None:
                            assert evidence.get('unavailable_reason') or rg.get('unavailable_reason')
            r['native_geometry']=bool(valid and all(side['geometry'].get(k) is True for side in sides for k in GEOMETRY_CHECKS))
        common=bool(valid and len(identities)==len(complete)==2 and identities[0] and identities[0]==identities[1] and all(complete))
        assert not r['raw_DHA'] or (valid and r['dual_Dock'])
        assert not r['native_geometry'] or valid
        r['identity']=identities[0] if valid else None
        for mode in MODES:
            state=source['modes'][mode]['state']
            assert state in ['S','D','U','no_detected_potential_stereo','unsupported_unresolved','invalid']
            assert (state=='invalid') == (not valid)
            if valid and r['potential_stereo']:assert state in ['S','D','U']
            if state=='no_detected_potential_stereo':assert not r['potential_stereo']
            if state=='S' and r.get('unsupported_screen_reasons'):state='U'
            resolved=state in ['S','no_detected_potential_stereo'] and not r.get('unsupported_screen_reasons')
            if resolved:assert common,'Resolved identity requires a complete common source identity.'
            qualified=resolved and r['native_geometry']
            r['modes'][mode]=dict(state=state,resolved_identity=resolved,native_qualified=qualified,
                StrictDHA=bool(resolved and r['raw_DHA']),JointHit=bool(qualified and r['raw_DHA']),UniqueJointHit=False)
        rows.append(r)
    assert len({r['id'] for r in rows})==len(rows)
    for mode in MODES:
        seen=set()
        for r in sorted(rows,key=lambda x:(x['dataset'],x['model'],x['pair'],x['replicate'])):
            key=(r['dataset'],r['model'],r['pair'],r['identity'])
            if r['modes'][mode]['JointHit'] and key not in seen:
                r['modes'][mode]['UniqueJointHit']=True;seen.add(key)
    summaries=[]
    for ds,model in sorted({(r['dataset'],r['model']) for r in rows}):
        rs=[r for r in rows if (r['dataset'],r['model'])==(ds,model)]
        npairs,nrep=(100,20) if ds=='A100' else (10,32)
        assert {(r['pair'],r['replicate']) for r in rs}=={(p,k) for p in range(npairs) for k in range(nrep)},'Incomplete scheduled grid.'
        v=sum(r['chemical_valid'] for r in rs);p=sum(r['chemical_valid'] and r['potential_stereo'] for r in rs)
        for mode in MODES:
            states=collections.Counter(r['modes'][mode]['state'] for r in rs)
            assert sum(states[k] for k in ['S','D','U'])==p
            s=dict(dataset=ds,model=model,mode=mode,attempts=len(rs),chemical_valid=v,potential_stereo_pairs=p,
                state_counts=dict(states),raw_DHA_hits=sum(r['raw_DHA'] for r in rs),raw_DHA_all=sum(r['raw_DHA'] for r in rs)/len(rs))
            for field in ['StrictDHA','JointHit','UniqueJointHit','native_qualified']:
                hits=sum(r['modes'][mode][field] for r in rs);s[field]=hits;s[field+'_all']=hits/len(rs);s[field+'_conditional_chemical']=proportion(hits,v)
                s[field+'_bootstrap_all']=ci_pairs(rs,lambda r,f=field:r['modes'][mode][f],lambda r:True)
                s[field+'_bootstrap_conditional_chemical']=ci_pairs(rs,lambda r,f=field:r['modes'][mode][f],lambda r:r['chemical_valid'])
            for st in ['S','D','U']:
                s[st+'_potential_rate']=proportion(states[st],p)
                s[st+'_bootstrap_potential']=ci_pairs(rs,lambda r,k=st:r['modes'][mode]['state']==k,lambda r:r['chemical_valid'] and r['potential_stereo'])
            summaries.append(s)
    return rows,summaries

def pose_summaries(inputs,native_rows):
    if any(r.get('torsion_protocol')!=TORSION_PROTOCOL for r in inputs):
        raise ValueError('Pose rows must use the complete-mapping, all-endpoint torsion protocol.')
    expected={r['id'] for r in native_rows if r['model'] in ['Full','LateFusion'] and r['modes']['geometry_0']['UniqueJointHit']}
    assert len(inputs)==len({r['id'] for r in inputs}) and {r['id'] for r in inputs}==expected,'Pose cohort must exactly match supported unique joint hits.'
    out=[]
    for model in ['Full','LateFusion']:
        for ds in ['A100','R10']:
            rs=[r for r in inputs if(r['model'],r['dataset'])==(model,ds)]
            if not rs:continue
            s=dict(model=model,dataset=ds,n=len(rs),native_dock_both_le2=sum(r['native_dock_both_le2'] for r in rs))
            for field in ['native_AB_internal','dock_AB_internal','native_dock_A_internal','native_dock_B_internal','native_dock_A_fixed','native_dock_B_fixed','native_dock_max_fixed','torsion_max','torsion_mean']:
                s[field]=cluster_describe(rs,field)
            s['pose_retention_fraction']=cluster_describe(rs,'native_dock_both_le2')
            s['torsion_max_gt30_fraction_among_torsion_eligible']=cluster_describe([dict(r,torsion_max_gt30=(r['torsion_max']>30) if r['torsion_max'] is not None else None) for r in rs],'torsion_max_gt30')
            for field in ['dock_AB_internal','native_dock_max_fixed','native_dock_mean_internal']:
                corr=spearmanr([r['native_AB_internal'] for r in rs],[r[field] for r in rs]);s['native_AB_vs_'+field]=dict(spearman_r_descriptive=float(corr.statistic),inferential_p_not_reported='Molecules are clustered within target pairs; this is a descriptive association.')
            out.append(s)
    return out

def strain_endpoints(inputs):
    rows=[];cache={}
    def info(s):
        if s not in cache:cache[s]=identity_info(s)
        return cache[s]
    for source in inputs:
        r=dict(source)
        r.pop('admitted',None)
        a=info(r.get('label_source_identity'));b=info(r.get('final_identity'))
        if not r['available']:state='calculation_unavailable'
        elif a is None or b is None:state='identity_evidence_unavailable'
        elif a['unsupported'] or b['unsupported']:state='unsupported_unresolved'
        elif a['connectivity']!=b['connectivity']:state='connectivity_change_or_serialization_unresolved'
        elif not r.get('source_identity_complete',False) or not a['complete'] or not b['complete']:state='incomplete_identity_unresolved'
        elif a['identity']==b['identity']:state='complete_supported_label_match'
        else:state='complete_supported_label_difference'
        r.update(stereo_evidence_state=state,geometry_preservation_certified=False,
            conditional_energy_proxy_admitted=bool(r['available'] and state=='complete_supported_label_match' and r['hydrogen_converged'] and r['local_converged'] and r['nonnegative']))
        rows.append(r)
    out=[]
    for ds,model in sorted({(r['dataset'],r['model']) for r in rows}):
        rs=[r for r in rows if(r['dataset'],r['model'])==(ds,model)];ad=[r for r in rs if r['conditional_energy_proxy_admitted']]
        out.append(dict(dataset=ds,model=model,valid_native_sides=len(rs),available=sum(r['available'] for r in rs),admitted=len(ad),coverage_all_valid_sides=len(ad)/len(rs),coverage_bootstrap=cluster_describe(rs,'conditional_energy_proxy_admitted'),identity_states=dict(collections.Counter(r['stereo_evidence_state'] for r in rs)),unavailable_reasons=dict(collections.Counter(r.get('reason','unspecified') for r in rs if not r['available'])),proxy_energy_per_heavy_atom=cluster_describe(ad,'strain_per_heavy_atom') if ad else dict(n=0),overlapping_convergence_failures=dict(H_not_converged=sum(r['available'] and not r['hydrogen_converged'] for r in rs),local_not_converged=sum(r['available'] and not r['local_converged'] for r in rs),negative_drop=sum(r['available'] and not r['nonnegative'] for r in rs))))
        if ad:out[-1]['proxy_energy_per_heavy_atom'].update(p95=float(np.quantile([r['strain_per_heavy_atom'] for r in ad],.95)),max=max(r['strain_per_heavy_atom'] for r in ad))
    return rows,out

def parallel_unique_endpoints(rows):
 summaries=[];flags={r['id']:dict(id=r['id'],dataset=r['dataset'],model=r['model'],pair=r['pair'],replicate=r['replicate'],modes={}) for r in rows}
 for ds,model in sorted({(r['dataset'],r['model']) for r in rows}):
  rs=sorted([r for r in rows if(r['dataset'],r['model'])==(ds,model)],key=lambda r:(r['pair'],r['replicate']))
  for mode in MODES:
   selected={k:[] for k in ['I','G','Q','J']};seen={k:set() for k in selected};passed=collections.Counter()
   for r in rs:
    z=r['modes'][mode];predicates=dict(I=z['resolved_identity'],G=r['native_geometry'],Q=z['native_qualified'],J=z['JointHit'])
    per={}
    for field,pred in predicates.items():
     per[field]=False
     if not pred:continue
     passed[field]+=1;ids=r['identity_sides']
     assert r['chemical_valid'] and len(ids)==2 and all(ids)
     if field!='G':
      assert ids[0]==ids[1] and all(r['stereo_complete_sides'])
      key=(r['pair'],ids[0])
     else:key=(r['pair'],ids[0],ids[1])
     if key not in seen[field]:
      seen[field].add(key);selected[field].append(r['id']);per[field]=True
    flags[r['id']]['modes'][mode]=per
   s=dict(dataset=ds,model=model,mode=mode,attempts=len(rs),chemical_valid=sum(r['chemical_valid'] for r in rs),columns={})
   for field in selected:
    ss=set(selected[field]);assert len(ss)==len(seen[field])<=passed[field]
    for r in rs:
     if field=='J':assert (r['id'] in ss)==r['modes'][mode]['UniqueJointHit']
    s['columns'][field]=dict(attempts_passing=passed[field],unique_count=len(ss),key_semantics='ordered recorded (A identity, B identity) pair; may be partial or different; NOT a count of confirmed stereoisomers' if field=='G' else 'common complete supported source identity within target pair',all_attempt_yield=ci_pairs(rs,lambda r,s=ss:r['id'] in s,lambda r:True))
   summaries.append(s)
 return summaries,list(flags.values())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['native-rows','affinity-rows','geometry-records','pose-rows','strain-rows','frozen-strata','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    p.add_argument('--chemistry-rows',type=pathlib.Path,help='Optional chemistry attempts JSONL for property/qualified scaffold joins.')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    geometry=read(args.geometry_records)
    nr,ns=native_endpoints(read(args.native_rows),geometry,read(args.affinity_rows));poses=read(args.pose_rows)
    ps=pose_summaries(poses,nr);sr,ss=strain_endpoints(read(args.strain_rows));pu,pf=parallel_unique_endpoints(nr)
    for name,data in [('NATIVE_ROWS.json',nr),('NATIVE_SUMMARY.json',ns),('POSE_SUMMARY.json',ps),('STRAIN_ROWS.json',sr),('STRAIN_SUMMARY.json',ss),('PARALLEL_UNIQUE_SUMMARY.json',pu),('PARALLEL_UNIQUE_FLAGS.json',pf)]:write(args.output/name,data)
    if args.chemistry_rows:
        from native_chemistry_join import qualified_chemistry
        cr=[json.loads(line) for line in args.chemistry_rows.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        cp,cq,cf,protocol=qualified_chemistry(nr,cr)
        for name,data in [('CHEMISTRY_PROPERTY_SUMMARY.json',cp),('QUALIFIED_CHEMISTRY_SUMMARY.json',cq),('QUALIFIED_CHEMISTRY_ROWS.json',cf),('QUALIFIED_CHEMISTRY_PROTOCOL.json',protocol)]:write(args.output/name,data)
    from native_secondary_metrics import secondary_outputs
    for name,data in secondary_outputs(nr,poses,geometry,read(args.frozen_strata)).items():write(args.output/name,data)
    print('Native, pose and conditional MMFF94s local relaxation-energy summaries completed.')
if __name__=='__main__':main()
