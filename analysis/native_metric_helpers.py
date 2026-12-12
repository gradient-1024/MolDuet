"""Portable numerical and label-identity helpers for frozen scientific rows."""
import re
import numpy as np
from rdkit import Chem
from native_cumulene import has_unsupported_cumulene
MODES=['geometry_0','geometry_0.001','geometry_0.01']
_draws={}
def describe(xs):
 a=np.asarray(xs,float)
 return dict(n=len(xs),mean=float(a.mean()),median=float(np.median(a)),q25=float(np.quantile(a,.25)),q75=float(np.quantile(a,.75))) if len(xs) else dict(n=0)

def proportion(num,den):return num/den if den else None

def ci_pairs(rr,predicate,denominator):
 n=100 if rr[0]['dataset']=='A100' else 10
 a=np.array([sum(predicate(r) for r in rr if r['pair']==i) for i in range(n)])
 b=np.array([sum(denominator(r) for r in rr if r['pair']==i) for i in range(n)])
 rng=np.random.default_rng(20261017);idx=rng.integers(0,n,size=(20000,n))
 num=a[idx].sum(1);den=b[idx].sum(1);valid=den>0
 return dict(estimate=proportion(int(a.sum()),int(b.sum())),ci95=np.quantile(num[valid]/den[valid],[.025,.975]).tolist() if valid.any() else None,bootstrap_valid=int(valid.sum()),unit='target_pair',draws=20000,seed=20261017)
def cluster_describe(rs,field):
 ds=rs[0]['dataset'];n=100 if ds=='A100' else 10
 if n not in _draws:
  ix=np.random.default_rng(20261017).integers(0,n,size=(20000,n));c=np.zeros((20000,n),np.int16)
  np.add.at(c,(np.repeat(np.arange(20000),n),ix.ravel()),1);_draws[n]=c
 keep=[r for r in rs if r.get(field) is not None]
 if not keep:return dict(n=0)
 x=np.asarray([r[field] for r in keep],float);pairs=np.asarray([r.get('pair',int(re.search(r'_p(\d+)_r',r['id']).group(1))) for r in keep])
 order=np.argsort(x);x=x[order];pairs=pairs[order];means=[];medians=[]
 for i in range(0,20000,500):
  weights=_draws[n][i:i+500,pairs];total=weights.sum(1);valid=total>0;weights=weights[valid];total=total[valid]
  means.extend(((weights*x).sum(1)/total).tolist())
  cum=weights.cumsum(1);lo=np.argmax(cum>(total-1)[:,None]//2,axis=1);hi=np.argmax(cum>total[:,None]//2,axis=1)
  medians.extend(((x[lo]+x[hi])/2).tolist())
 return dict(**describe(x),mean_ci95=np.quantile(means,[.025,.975]).tolist(),median_ci95=np.quantile(medians,[.025,.975]).tolist(),bootstrap_valid=len(means),bootstrap_draws=20000,bootstrap_seed=20261017,bootstrap_unit='target_pair',target_pairs_with_observations=len(set(pairs.tolist())))

def identity_info(s):
 if not s:return None
 m=Chem.MolFromSmiles(s)
 if m is None:return None
 m=Chem.RemoveHs(m);Chem.AssignStereochemistry(m,cleanIt=True,force=True)
 ps=list(Chem.FindPotentialStereo(m))
 unsupported=any(str(p.type) not in ['Atom_Tetrahedral','Bond_Double'] for p in ps) or any(a.GetChiralTag() not in [Chem.ChiralType.CHI_UNSPECIFIED,Chem.ChiralType.CHI_TETRAHEDRAL_CW,Chem.ChiralType.CHI_TETRAHEDRAL_CCW] for a in m.GetAtoms())
 cumulene=has_unsupported_cumulene(m)
 return dict(identity=Chem.MolToSmiles(m,isomericSmiles=True),connectivity=Chem.MolToSmiles(m,isomericSmiles=False),complete=all(str(p.specified)=='Specified' for p in ps),unsupported=unsupported or cumulene)
