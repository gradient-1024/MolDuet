"""Summarize the shared +10/+20/+50 kcal/mol MaxVina acceptance bounds."""
import argparse
from pathlib import Path
from current_inputs import ROOT, read, save
from dock_acceptance import accepted_dual_score
from revised_metrics import compute


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attempts',type=Path,default=ROOT/'results/current/affinity/attempts.json')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();original=read(a.attempts);results={}
    for bound in (10.0,20.0,50.0):
        rows=[]
        for r in original:
            accepted=bool(r['chemical_valid'] and r['raw_dual_Dock'] and accepted_dual_score(r['scores'],bound))
            rows.append(dict(r,dual_Dock=accepted,MaxVina=max(r['scores']) if accepted else None,
                             DHA=bool(accepted and all(s<t for s,t in zip(r['scores'],r['reference_scores'])))))
        results[str(int(bound))]=compute(rows,draws=1)[0]
    save(a.output,dict(unit='kcal/mol',bounds=results))

if __name__=='__main__':main()
