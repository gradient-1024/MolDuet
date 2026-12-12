"""Summarize dual-hit rates per attempt and per valid molecule and all successful signed MaxVina scores."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from molduet.naming import MODEL_NAMES, PANEL_NAMES
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
from current_inputs import ROOT,read,load_attempts,compare,save
from revised_metrics import compute

def summarize(rows):
    return compute(rows,draws=1)[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'results/reproduced_summary.json')
    a=p.parse_args();rows=load_attempts(a.root);result=summarize(rows)
    if a.verify:compare(result,read(a.root/'results/current/affinity/summary.json'))
    save(a.output,result)
    for r in result:
        print(PANEL_NAMES[r['dataset']],MODEL_NAMES.get(r['model'],r['model']),'dual hits',r['DHA_hits'],'hit rate per attempt',r['DHA_all_percent'],'hit rate per valid molecule',r['DHA_valid_percent'],'mean MaxVina',r['MaxVina_mean'],'population',r['population'])
if __name__=='__main__':main()
