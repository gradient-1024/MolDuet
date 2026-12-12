"""Summaries and shared whole-pair bootstrap from scientific attempt records.
Input rows carry chemical_valid, dual_Dock, DHA, MaxVina, model, dataset, pair,
replicate and evaluation_population. Each included model contains its full
scheduled grid. Graph-GA
uses the selected_after_search evaluation population.
"""
import argparse,csv,json,math,pathlib,statistics
import numpy as np
try:
 from .benchmark_policy import validate_attempt_grid
 from .dock_acceptance import accepted_dual_score
except ImportError:
 from benchmark_policy import validate_attempt_grid
 from dock_acceptance import accepted_dual_score
SEED=20261017
DRAWS=20000
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))

def write(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')

def csvout(p,rows):
 with pathlib.Path(p).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def finite(v):return isinstance(v,(int,float)) and math.isfinite(v)

def interval(x):
 a=np.asarray(x);a=a[np.isfinite(a)]
 return np.quantile(a,[.025,.975]).tolist() if len(a) else None

def ratio(n,d):return np.divide(n,d,out=np.full(np.shape(n),np.nan),where=d>0)

def compute(rows,draws=DRAWS,seed=SEED):
 policy=validate_attempt_grid(rows)
 tables=[];pairs=[];boot={};delta={}
 for ds in policy['panels']:
  npair=policy[ds]['pairs'];nrep=policy[ds]['attempts_per_pair']
  idx=np.random.default_rng(seed).integers(0,npair,size=(draws,npair));samples={};stats={}
  for model in sorted({r['model'] for r in rows if r['dataset']==ds}):
   rr=[r for r in rows if (r['dataset'],r['model'])==(ds,model)]
   assert len(rr)==npair*nrep
   assert {(r['pair'],r['replicate']) for r in rr}=={(p,i) for p in range(npair) for i in range(nrep)}
   pp=[]
   for p in range(npair):
    a=[r for r in rr if r['pair']==p];s=[r['MaxVina'] for r in a if r['dual_Dock']]
    pp.append(dict(dataset=ds,model=model,pair=p,attempts=len(a),chemical_valid=sum(r['chemical_valid'] for r in a),dual_Dock=len(s),hits=sum(r['DHA'] for r in a),score_sum=sum(s),MaxVina_mean=statistics.mean(s) if s else None))
   pairs.extend(pp);scores=[r['MaxVina'] for r in rr if r['dual_Dock']]
   n=len(rr);v=sum(r['chemical_valid'] for r in rr);h=sum(r['DHA'] for r in rr)
   assert 0<=h<=len(scores)<=v<=n
   su=dict(dataset=ds,model=model,attempts=n,chemical_valid=v,dual_Dock=len(scores),DHA_hits=h,
    validity_percent=100*v/n,Dock_success_percent=100*len(scores)/n,DHA_all_percent=100*h/n,DHA_valid_percent=100*h/v if v else None,
    MaxVina_mean=statistics.mean(scores) if scores else None,MaxVina_median=statistics.median(scores) if scores else None,
    MaxVina_pair_macro=statistics.mean(p['MaxVina_mean'] for p in pp if p['MaxVina_mean'] is not None) if scores else None,
    positive_scores_retained=sum(x>0 for x in scores),scored_pairs=sum(p['dual_Dock']>0 for p in pp),
    population=rr[0]['evaluation_population'])
   tables.append(su);stats[model]={}
   nums={k:np.array([p[k] for p in pp],dtype=float) for k in ['attempts','chemical_valid','dual_Dock','hits','score_sum']}
   for metric,num,den,scale in [('DHA_all_percent','hits','attempts',100),('DHA_valid_percent','hits','chemical_valid',100),('validity_percent','chemical_valid','attempts',100),('Dock_success_percent','dual_Dock','attempts',100),('MaxVina_mean','score_sum','dual_Dock',1)]:
    x=scale*ratio(nums[num][idx].sum(1),nums[den][idx].sum(1));samples[model,metric]=x
    stats[model][metric]=dict(estimate=su[metric],CI95=interval(x),finite_draws=int(np.isfinite(x).sum()),numerator=float(nums[num].sum()),denominator=int(nums[den].sum()))
   m=np.array([p['MaxVina_mean'] if p['MaxVina_mean'] is not None else np.nan for p in pp]);ok=np.isfinite(m)
   x=ratio(np.where(ok,m,0)[idx].sum(1),ok[idx].sum(1));samples[model,'MaxVina_pair_macro']=x
   stats[model]['MaxVina_pair_macro']=dict(estimate=su['MaxVina_pair_macro'],CI95=interval(x),finite_draws=int(np.isfinite(x).sum()),scored_pairs=int(ok.sum()))
  boot[ds]=stats;delta[ds]={}
  for other in stats:
   if other=='Full' or 'Full' not in stats:continue
   delta[ds][other]={metric:dict(estimate=stats['Full'][metric]['estimate']-stats[other][metric]['estimate'],CI95=interval(samples['Full',metric]-samples[other,metric]),comparison='same target-pair bootstrap draws; own successful-score cohorts') for metric in stats['Full'] if stats['Full'][metric]['estimate'] is not None and stats[other][metric]['estimate'] is not None}
   common=[p for p in range(npair) if next(z for z in pairs if (z['dataset'],z['model'],z['pair'])==(ds,'Full',p))['dual_Dock'] and next(z for z in pairs if (z['dataset'],z['model'],z['pair'])==(ds,other,p))['dual_Dock']]
   dif=np.array([next(z for z in pairs if (z['dataset'],z['model'],z['pair'])==(ds,'Full',p))['MaxVina_mean']-next(z for z in pairs if (z['dataset'],z['model'],z['pair'])==(ds,other,p))['MaxVina_mean'] for p in common])
   if len(dif):
    draws_common=np.random.default_rng(seed).integers(0,len(dif),(draws,len(dif)))
    delta[ds][other]['MaxVina_common_pair_difference']=dict(estimate=float(dif.mean()),CI95=interval(dif[draws_common].mean(1)),pairs=common,comparison='equal weighting of target pairs with >=1 successful dual score in both models; no matched-molecule claim')
 return tables,pairs,dict(seed=seed,draws=draws,unit='whole target pair',interval='95% percentile',statistics=boot,Full_minus=delta)

def main():
 p=argparse.ArgumentParser();p.add_argument('--attempts',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True)
 a=p.parse_args();rows=read(a.attempts)
 assert len(rows)==len({r['id'] for r in rows})
 for r in rows:
  assert r['reference_complete'] and all(map(finite,r['reference_scores']))
  assert not r['dual_Dock'] or accepted_dual_score(r['scores'])
  assert not r['dual_Dock'] or (r['chemical_valid'] and r['MaxVina']==max(r['scores']) and all(map(finite,r['scores'])))
  assert r['DHA']==bool(r['dual_Dock'] and all(s<t for s,t in zip(r['scores'],r['reference_scores'])))
 if a.output.exists():raise FileExistsError('Choose a new output directory')
 a.output.mkdir(parents=True)
 table,pairs,boot=compute(rows)
 write(a.output/'summary.json',table);csvout(a.output/'summary.csv',table)
 write(a.output/'per_pair.json',pairs);write(a.output/'bootstrap.json',boot)
if __name__=='__main__':main()
