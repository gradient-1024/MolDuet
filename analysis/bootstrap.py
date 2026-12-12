"""Shared whole-target-pair bootstrap for the current named endpoints."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
from current_inputs import ROOT,read,load_attempts,compare,save
from revised_metrics import compute,SEED,DRAWS,interval,ratio
import numpy as np

def pooled_bootstrap(numerator, denominator, indices):
    """Resample whole clusters before taking the pooled numerator/denominator ratio."""
    numerator=np.asarray(numerator,float);denominator=np.asarray(denominator,float)
    samples=ratio(numerator[indices].sum(axis=1),denominator[indices].sum(axis=1))
    estimate=float(numerator.sum()/denominator.sum()) if denominator.sum() else None
    return dict(estimate=estimate,CI95=interval(samples),finite_draws=int(np.isfinite(samples).sum())),samples


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--draws',type=int,default=DRAWS)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    if a.draws<=0:p.error('--draws must be positive')
    if a.verify and (a.seed!=SEED or a.draws!=DRAWS):p.error('--verify requires the paper seed and draw count')
    if a.output.exists():p.error('--output must be new')
    summary,pairs,boot=compute(load_attempts(a.data_root),draws=a.draws,seed=a.seed)
    if a.verify:compare(boot,read(a.data_root/'results/current/affinity/bootstrap.json'))
    for name,obj in [('summary.json',summary),('per_pair.json',pairs),('bootstrap.json',boot)]:save(a.output/name,obj)
    print('Computed',a.draws,'shared whole-pair draws; Graph-GA retains its selected-output population.')
if __name__=='__main__':main()
