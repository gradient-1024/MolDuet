"""Recompute LaMGen paper endpoints from retained graphs and unfiltered Dock scores.

Requires Python >=3.10, numpy 1.26.4 and rdkit 2024.03.4. Run from any working
directory: python baselines/lamgen/metrics.py --output /path/to/scientific-results
Input files are resolved under results/lamgen in the repository. No sampling or docking is rerun.
"""
from pathlib import Path
import argparse, collections, json, math, statistics, sys, zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from molduet.naming import PANEL_NAMES, METRIC_NAMES
import numpy as np
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import Crippen, Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Contrib.SA_Score import sascorer

HERE=Path(__file__).resolve().parents[2]/'results/lamgen'
PROPS=('QED','SA_raw','MW','logP','TPSA','heavy_atoms','rotatable_bonds')
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def constitutional(m):
 c=Chem.Mol(m);Chem.RemoveStereochemistry(c)
 return Chem.MolToSmiles(c,canonical=True,isomericSmiles=True)
def scaffold(m):
 c=MurckoScaffold.GetScaffoldForMol(m)
 return constitutional(c) if c.GetNumAtoms() else '[ACYCLIC]'
def describe(m):
 return dict(QED=float(QED.qed(m)),SA_raw=float(sascorer.calculateScore(m)),MW=float(Descriptors.MolWt(m)),logP=float(Crippen.MolLogP(m)),TPSA=float(rdMolDescriptors.CalcTPSA(m)),heavy_atoms=m.GetNumHeavyAtoms(),rotatable_bonds=rdMolDescriptors.CalcNumRotatableBonds(m))
def stats(v):
 if not v:return dict(n=0,mean=None,median=None,sd=None,minimum=None,maximum=None)
 return dict(n=len(v),mean=math.fsum(v)/len(v),median=statistics.median(v),sd=statistics.stdev(v) if len(v)>1 else 0.,minimum=min(v),maximum=max(v))
def diversity(keys,fps):
 f=[fps[k] for k in keys];n=len(f)
 if not n:return dict(n=0,offdiagonal=None,including_diagonal_N2=None)
 s=math.fsum(math.fsum(DataStructs.BulkTanimotoSimilarity(x,f[:i])) for i,x in enumerate(f) if i)
 return dict(n=n,offdiagonal=1-s/(n*(n-1)/2) if n>1 else None,including_diagonal_N2=1-(n+2*s)/(n*n))
def affinity(rr,bound):
 valid=[r for r in rr if r['chemical_valid']]
 dock=[r for r in valid if r['raw_dual_Dock'] and (bound is None or r['raw_MaxVina']<=bound)]
 hit=lambda r: all(a<b for a,b in zip(r['side_scores'],r['reference_scores']))
 h=sum(hit(r) for r in dock);pairs=sorted(set(r['pair'] for r in rr));tot=[]
 for p in pairs:
  pp=[r for r in rr if r['pair']==p];vv=[r for r in valid if r['pair']==p];dd=[r for r in dock if r['pair']==p]
  tot.append([len(pp),len(vv),sum(hit(r) for r in dd),len(dd),math.fsum(r['raw_MaxVina'] for r in dd)])
 x=np.asarray(tot,dtype=float);rng=np.random.default_rng(20261017)
 ix=rng.integers(0,len(pairs),size=(20000,len(pairs)));b=x[ix].sum(axis=1)
 return dict(threshold=bound,attempts=len(rr),chemical_valid=len(valid),dual_Dock=len(dock),DHA_hits=h,Attempt_DHA_percent=100*h/len(rr),Valid_DHA_percent=100*h/len(valid),MaxVina=stats([r['raw_MaxVina'] for r in dock]),Attempt_DHA_percent_95CI=np.quantile(100*b[:,2]/b[:,0],[.025,.975]).tolist(),Valid_DHA_percent_95CI=np.quantile(100*b[:,2]/b[:,1],[.025,.975]).tolist(),MaxVina_mean_95CI=np.quantile(b[:,4]/b[:,3],[.025,.975]).tolist(),bootstrap_draws=20000,bootstrap_unit='whole_target_pair',seed=20261017)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
 if args.output.resolve()==HERE:ap.error('Choose a separate output directory.')
 if rdBase.rdkitVersion!='2024.03.4':raise RuntimeError('RDKit 2024.03.4 is required for these molecular descriptors.')
 RDLogger.DisableLog('rdApp.*');rows=load(HERE/'LaMGen_attempts.json');protocol=load(HERE/'LaMGen_protocol.json')
 bound=protocol['docking']['score_upper_bound_kcal_mol'];fps={}
 with zipfile.ZipFile(HERE/'LaMGen_graphs.zip') as archive:
  names=set(archive.namelist())
  for r in rows:
   name=r['id']+'/graph.rdkit.bin';valid=False
   if name in names:
    m=Chem.Mol(archive.read(name))
    try:
     Chem.SanitizeMol(m);valid=m.GetNumAtoms()>0 and len(Chem.GetMolFrags(m))==1 and not any(a.GetNumRadicalElectrons() for a in m.GetAtoms())
    except Chem.rdchem.MolSanitizeException:valid=False
   if valid!=r['chemical_valid']:raise ValueError('Chemical-admission mismatch: '+r['id'])
   if valid:
    p=describe(m)
    if any(abs(p[k]-r['properties'][k])>1e-8 for k in PROPS):raise ValueError('Molecular-descriptor mismatch: '+r['id'])
    r.update(properties=p,connectivity=constitutional(m),scaffold=scaffold(m))
    fps.setdefault(r['connectivity'],FP.GetFingerprint(m))
   if r['raw_dual_Dock'] and r['raw_MaxVina']!=max(r['side_scores']):raise ValueError('MaxVina mismatch: '+r['id'])
   r['dual_Dock']=bool(valid and r['raw_dual_Dock'] and r['raw_MaxVina']<=bound)
   r['MaxVina']=r['raw_MaxVina'] if r['dual_Dock'] else None
   r['DHA']=bool(r['dual_Dock'] and all(a<b for a,b in zip(r['side_scores'],r['reference_scores'])))
 train={};ts=set()
 for identity in load(HERE/'LaMGen_training_reference.json')['identities']:
  m=Chem.MolFromSmiles(identity);train.setdefault(constitutional(m),m);ts.add(scaffold(m))
 tf=[FP.GetFingerprint(m) for m in train.values()];snn={k:max(DataStructs.BulkTanimotoSimilarity(v,tf)) for k,v in fps.items()}
 summary={}
 for d in ('A100','R10'):
  rr=[r for r in rows if r['dataset']==d];valid=[r for r in rr if r['chemical_valid']];unique={}
  for r in valid:unique.setdefault(r['connectivity'],r)
  sc=set(r['scaffold'] for r in valid)
  summary[d]=dict(attempts=len(rr),chemical_valid=len(valid),chemical_valid_conformers=sum(r['conformer_valid'] for r in valid),chemical_valid_graph_only=sum(not r['conformer_valid'] for r in valid),validity_percent=100*len(valid)/len(rr),unique_connectivity=len(unique),unique_scaffolds=len(sc),unique_recorded_label_keys=len(set(r['recorded_identity'] for r in valid)),diversity_connectivity_unique=diversity(list(unique),fps),diversity_all_valid_attempts=diversity([r['connectivity'] for r in valid],fps),properties_attempt_weighted={k:stats([r['properties'][k] for r in valid]) for k in PROPS},properties_connectivity_unique={k:stats([r['properties'][k] for r in unique.values()]) for k in PROPS},novelty_connectivity_count=len(set(unique)-set(train)),novelty_connectivity_fraction=len(set(unique)-set(train))/len(unique),novelty_scaffold_count=len(sc-ts),novelty_scaffold_fraction=len(sc-ts)/len(sc),nearest_training_similarity_unique=stats([snn[k] for k in unique]),docking=affinity(rr,bound),score_upper_bound_sensitivity={str(int(t)) if t is not None else 'all':affinity(rr,t) for t in [10.,20.,50.,None]})
 args.output.mkdir(parents=True,exist_ok=True)
 save(args.output/'LaMGen_summary.json',summary);save(args.output/'LaMGen_attempts.json',rows)
 for d,s in summary.items():
  a=s['docking'];print(PANEL_NAMES[d],'valid',s['chemical_valid'],'dual Dock',a['dual_Dock'],METRIC_NAMES['DHA_hits'],a['DHA_hits'],'Mean MaxVina',a['MaxVina']['mean'])
if __name__=='__main__':main()
