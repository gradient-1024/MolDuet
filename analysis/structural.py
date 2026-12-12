"""Aggregate native identity, geometry, pose and MMFF94s local relaxation-energy evidence."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse,subprocess,sys
from current_inputs import ROOT,read,compare

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--inputs',type=Path,help='Default: ROOT/results/current/native')
    p.add_argument('--geometry-records',type=Path,help='Coordinate-derived GEOMETRY_RECORDS.json')
    p.add_argument('--affinity-rows',type=Path,help='Current accepted/raw Dock rows; default ROOT/results/current/affinity/attempts.json')
    p.add_argument('--asset-dir',type=Path,help='Retained CLI option; extract current_metrics.zip before analysis')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--analysis',choices=['all','stereo','poses'],default='all',help='Current interdependent endpoints are recomputed together for each selection')
    p.add_argument('--verify-against',type=Path)
    a=p.parse_args();base=a.inputs or a.root/'results/current/native'
    if a.output.exists():p.error('--output must be new')
    command=[sys.executable,str(Path(__file__).with_name('native_metrics.py')),'--output',str(a.output)]
    for flag,name in [('native-rows','NATIVE_ROWS.json'),('geometry-records','GEOMETRY_RECORDS.json'),('pose-rows','POSE_ROWS.json'),('strain-rows','STRAIN_ROWS.json'),('frozen-strata','FROZEN_STRATA.json')]:
        path=a.geometry_records if flag=='geometry-records' and a.geometry_records else base/name
        read(path);command += ['--'+flag,str(path)]
    chem=a.root/'results/current/chemistry/attempts.jsonl'
    if not chem.is_file():p.error('Extract current_metrics.zip to obtain chemistry/attempts.jsonl')
    command += ['--chemistry-rows',str(chem)]
    affinity=a.affinity_rows or a.root/'results/current/affinity/attempts.json'
    read(affinity);command += ['--affinity-rows',str(affinity)]
    subprocess.run(command,check=True)
    if a.verify_against:
        outputs=sorted(a.output.glob('*.json'))
        for q in outputs:compare(read(q),read(a.verify_against/q.name))
        print(f'Verified all {len(outputs)} structural output JSON files, including protocol metadata.')
if __name__=='__main__':main()
