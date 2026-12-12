"""Explicit-input secondary summaries for native metric records.

Endpoint eligibility is derived from the supplied evidence. Stratum weights
are fixed scientific inputs. Geometry uses three-valued check outcomes and reports missingness.
"""
import collections
import numpy as np
from scipy.stats import spearmanr
from native_metric_helpers import MODES

GEOM=['bond_lengths','bond_angles','internal_steric_clash','aromatic_ring_flatness',
      'double_bond_flatness','protein-ligand_maximum_distance',
      'minimum_distance_to_protein','volume_overlap_with_protein']
MODELS=['Full','FuseDiff','LateFusion','N1','N3']
_draws={}
def draws(n):
    if n not in _draws:
        ix=np.random.default_rng(20261017).integers(0,n,size=(20000,n));c=np.zeros((20000,n),np.int16)
        np.add.at(c,(np.repeat(np.arange(20000),n),ix.ravel()),1);_draws[n]=c
    return _draws[n]
def estimate_ci(point,values):
    values=np.asarray(values,float);good=np.isfinite(values)
    return dict(estimate=float(point) if point is not None and np.isfinite(point) else None,
        ci95=np.quantile(values[good],[.025,.975]).tolist() if good.any() else None,
        valid_bootstrap=int(good.sum()),draws=20000,seed=20261017,unit='target_pair')
def divide(a,b):
    a=np.asarray(a);b=np.asarray(b)
    return np.divide(a,b,out=np.full(np.broadcast_shapes(a.shape,b.shape),np.nan),where=b>0)
def ratio(a,b):return a/b if b else None

def stereo_summaries(rows,frozen):
    groups={};rates=[];strata=[];standard=[]
    keys=[(str(k) if k<4 else '4+',e) for k in range(5) for e in [False,True]]
    def stratum(r):
        k=r['tetra_centers'];return (str(k) if k<4 else '4+',bool(r['double_centers']))
    for ds,n in [('A100',100),('R10',10)]:
        boot=draws(n)
        for model in MODELS:
            rs=[r for r in rows if(r['dataset'],r['model'])==(ds,model)]
            potential=[r for r in rs if r['chemical_valid'] and r['potential_stereo']]
            den=np.bincount([r['pair'] for r in potential],minlength=n);denboot=boot@den;eligible=den>0
            ns=np.zeros((n,len(keys)),int)
            for r in potential:ns[r['pair'],keys.index(stratum(r))]+=1
            for mode in MODES:
                cs=np.zeros((n,len(keys),3),int)
                for r in potential:cs[r['pair'],keys.index(stratum(r)),['S','D','U'].index(r['modes'][mode]['state'])]+=1
                assert cs.sum()==ns.sum()==len(potential)
                bn=boot@ns;bc=np.einsum('bp,pks->bks',boot,cs,optimize=True);groups[(ds,model,mode)]=(ns,cs,bn,bc)
                z=dict(dataset=ds,model=model,mode=mode,attempts=len(rs),potential_pairs=len(potential),target_pairs_with_potential=int(eligible.sum()),states={})
                for j,st in enumerate(['S','D','U']):
                    counts=cs[:,:,j].sum(1);pairfrac=divide(counts,den)
                    macro_boot=divide(boot@np.nan_to_num(pairfrac),boot@eligible.astype(int))
                    z['states'][st]=dict(count=int(counts.sum()),conditional_potential=estimate_ci(ratio(counts.sum(),den.sum()),divide(boot@counts,denboot)),all_attempt_incidence=estimate_ci(counts.sum()/len(rs),(boot@counts)/len(rs)),pair_macro_conditional=estimate_ci(np.nanmean(pairfrac) if eligible.any() else None,macro_boot))
                for st in ['no_detected_potential_stereo','unsupported_unresolved','invalid']:
                    counts=np.bincount([r['pair'] for r in rs if r['modes'][mode]['state']==st],minlength=n)
                    z['states'][st]=dict(count=int(counts.sum()),all_attempt_incidence=estimate_ci(counts.sum()/len(rs),(boot@counts)/len(rs)))
                assert sum(v['count'] for v in z['states'].values())==len(rs)
                rates.append(z)
                for k,sk in enumerate(keys):
                    nk=int(ns[:,k].sum())
                    if not nk:continue
                    ss=dict(dataset=ds,model=model,mode=mode,tetra_bin=sk[0],EZ_present=sk[1],n=nk,states={})
                    for j,st in enumerate(['S','D','U']):ss['states'][st]=dict(count=int(cs[:,k,j].sum()),conditional=estimate_ci(cs[:,k,j].sum()/nk,divide(bc[:,k,j],bn[:,k])))
                    strata.append(ss)
    for ref in ['FuseDiff','LateFusion','N1','N3']:
        fa={(r['tetra_bin'],r['EZ_present']):r for r in frozen if(r['dataset'],r['model'])==('A100','Full')}
        fb={(r['tetra_bin'],r['EZ_present']):r for r in frozen if(r['dataset'],r['model'])==('A100',ref)}
        common=sorted(set(fa)&set(fb));weights=np.asarray([fa[k]['n']+fb[k]['n'] for k in common],float);weights/=weights.sum();ki=[keys.index(k) for k in common]
        for mode in MODES:
            z=dict(dataset='A100',comparator=ref,mode=mode,common_strata=[list(k) for k in common],frozen_weights=weights.tolist(),weighting='Original pooled valid-potential distribution, tetrahedral 0/1/2/3/4+ crossed with E/Z presence, restricted to common support; fixed weights in every bootstrap.',descriptive_not_causal=True,groups={})
            sampled={};sampled_bounds={}
            for model in ['Full',ref]:
                ns,cs,bn,bc=groups[('A100',model,mode)];nz=ns.sum(0)[ki]
                assert all(nz>0),'Frozen positive-weight stratum has no support in current data.'
                zz=dict(common_n=int(nz.sum()),all_potential_n=int(ns.sum()),states={})
                for j,st in enumerate(['S','D','U']):
                    point=float(np.sum(weights*cs.sum(0)[ki,j]/nz));values=divide(bc[:,ki,j],bn[:,ki]);samples=np.sum(weights[None,:]*values,axis=1);sampled[(model,st)]=samples
                    zz['states'][st]=estimate_ci(point,samples)
                    lower=np.nansum(weights[None,:]*values,axis=1);upper=lower+np.sum(weights[None,:]*np.isnan(values),axis=1)
                    sampled_bounds[(model,st)]=(lower,upper)
                    zz['states'][st].update(interval_scope='CI conditional on all positive frozen-weight strata being observed in the resample; not an unconditional CI when bootstrap strata are empty.',missing_stratum_bootstrap_envelope95=[float(np.quantile(lower,.025)),float(np.quantile(upper,.975))],envelope_interpretation='Descriptive percentile envelope assigning every missing-stratum rate its full [0,1] range, not a calibrated confidence interval.')
                assert abs(sum(x['estimate'] for x in zz['states'].values())-1)<1e-12
                z['groups'][model]=zz
            z['Full_minus_comparator']={}
            for st in ['S','D','U']:
                contrast=estimate_ci(z['groups']['Full']['states'][st]['estimate']-z['groups'][ref]['states'][st]['estimate'],sampled[('Full',st)]-sampled[(ref,st)])
                full_lower,full_upper=sampled_bounds[('Full',st)]
                other_lower,other_upper=sampled_bounds[(ref,st)]
                contrast.update(
                    interval_scope='CI conditional on both models having observations in every positive frozen-weight stratum in the same target-pair resample; not an unconditional CI when any such stratum is absent.',
                    missing_stratum_draws=contrast['draws']-contrast['valid_bootstrap'],
                    missing_stratum_percent=100*(contrast['draws']-contrast['valid_bootstrap'])/contrast['draws'],
                    missing_stratum_bootstrap_envelope95=[float(np.quantile(full_lower-other_upper,.025)),float(np.quantile(full_upper-other_lower,.975))],
                    envelope_interpretation='Descriptive percentile envelope for paired differences assigning every missing-stratum rate its full [0,1] range; not a calibrated confidence interval.')
                z['Full_minus_comparator'][st]=contrast
            standard.append(z)
    return rates,strata,standard

def geometry_and_pose_binary(native_rows,poses,geometry):
    geo=[];binary=[]
    for ds,n in [('A100',100),('R10',10)]:
        boot=draws(n)
        for model in MODELS:
            rs=[r for r in native_rows if(r['dataset'],r['model'])==(ds,model)];valid=[r for r in rs if r['chemical_valid']]
            vd=np.bincount([r['pair'] for r in valid],minlength=n)
            for field in GEOM+['all_eight']:
                checks=GEOM if field=='all_eight' else [field]
                assessed=[r for r in valid if all(type(s['geometry'].get(k)) is bool for s in geometry[r['id']]['sides'] for k in checks)]
                selected=[r for r in assessed if all(s['geometry'][k] is True for s in geometry[r['id']]['sides'] for k in checks)]
                ad=np.bincount([r['pair'] for r in assessed],minlength=n);hits=np.bincount([r['pair'] for r in selected],minlength=n)
                geo.append(dict(dataset=ds,model=model,check=field,success_pairs=len(selected),valid_pairs=len(valid),assessable_pairs=len(assessed),failed_pairs=len(assessed)-len(selected),missing_check_pairs=len(valid)-len(assessed),
                    all_attempt=estimate_ci(len(selected)/len(rs),(boot@hits)/len(rs)),conditional_valid_pair=estimate_ci(ratio(len(selected),len(valid)),divide(boot@hits,boot@vd)),failure_conditional_assessable=estimate_ci(ratio(len(assessed)-len(selected),len(assessed)),divide(boot@(ad-hits),boot@ad)),assessable_coverage_all_attempts=estimate_ci(len(assessed)/len(rs),(boot@ad)/len(rs))))
        for model in ['Full','LateFusion']:
            rs=[r for r in poses if(r['dataset'],r['model'])==(ds,model)]
            for name,field,op,cutoff in [('native_AB_internal_gt0.5','native_AB_internal','gt',.5),('torsion_max_gt30','torsion_max','gt',30),('torsion_max_gt60','torsion_max','gt',60),('torsion_max_gt90','torsion_max','gt',90),('both_native_dock_fixed_le2','native_dock_max_fixed','le',2)]:
                eligible=[r for r in rs if r.get(field) is not None];hit=[r for r in eligible if(r[field]>cutoff if op=='gt' else r[field]<=cutoff)]
                den=np.bincount([r['pair'] for r in eligible],minlength=n);counts=np.bincount([r['pair'] for r in hit],minlength=n)
                binary.append(dict(dataset=ds,model=model,endpoint=name,cohort_n=len(rs),eligible_n=len(eligible),hits=len(hit),conditional=estimate_ci(ratio(len(hit),len(eligible)),divide(boot@counts,boot@den))))
    return geo,binary

def ranks_weighted(values,weights):
    _,inverse=np.unique(values,return_inverse=True);order=np.argsort(inverse);start=np.r_[0,np.flatnonzero(np.diff(inverse[order]))+1]
    grouped=np.add.reduceat(weights[:,order],start,axis=1);ranks=grouped.cumsum(1)-(grouped-1)/2
    return ranks[:,inverse]
def weighted_correlations(x,y,weights):
    rx=ranks_weighted(x,weights);ry=ranks_weighted(y,weights);total=weights.sum(1);mean=(total+1)/2;xx=rx-mean[:,None];yy=ry-mean[:,None]
    return divide((weights*xx*yy).sum(1),np.sqrt((weights*xx*xx).sum(1)*(weights*yy*yy).sum(1)))
def pose_correlations(poses,native):
    out=[];contrast=[]
    for ds,n in [('A100',100),('R10',10)]:
        boot=draws(n)
        for model in ['Full','LateFusion']:
            rr=[r for r in poses if(r['dataset'],r['model'])==(ds,model)];pairs=[r['pair'] for r in rr];x=np.asarray([r['native_AB_internal'] for r in rr])
            for field in ['dock_AB_internal','native_dock_max_fixed','native_dock_mean_internal']:
                y=np.asarray([r[field] for r in rr]);values=[]
                if len(rr)>1:
                    for i in range(0,20000,500):values.extend(weighted_correlations(x,y,boot[i:i+500,pairs]).tolist())
                out.append(dict(dataset=ds,model=model,n=len(rr),x='native_AB_internal',y=field,spearman=estimate_ci(spearmanr(x,y).statistic if len(rr)>1 else None,np.asarray(values))))
        for mode in MODES:
            arrays={m:np.bincount([r['pair'] for r in native if(r['dataset'],r['model'])==(ds,m) and r['modes'][mode]['UniqueJointHit']],minlength=n) for m in ['Full','LateFusion']}
            a,b=arrays['Full'],arrays['LateFusion'];ba,bb=boot@a,boot@b;attempts=2000 if ds=='A100' else 320
            contrast.append(dict(dataset=ds,mode=mode,Full=int(a.sum()),N4=int(b.sum()),ratio=estimate_ci(ratio(a.sum(),b.sum()),divide(ba,bb)),difference_yield_pp=estimate_ci(100*(a.sum()-b.sum())/attempts,100*(ba-bb)/attempts)))
    return out,contrast

def secondary_outputs(native,poses,geometry,frozen):
    rates,strata,standard=stereo_summaries(native,frozen)
    geo,binary=geometry_and_pose_binary(native,poses,geometry)
    corr,contrast=pose_correlations(poses,native)
    return {'STEREO_RATES.json':rates,'STEREO_STRATA.json':strata,'STEREO_STANDARDIZED.json':standard,
        'GEOMETRY_SUMMARY.json':geo,'POSE_BINARY_ENDPOINTS.json':binary,
        'POSE_CORRELATION_BOOTSTRAP.json':corr,'N4_UNIQUE_CONTRAST.json':contrast}
