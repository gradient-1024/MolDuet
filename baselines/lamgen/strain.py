"""Recompute LaMGen conformer-energy endpoints using the MolDuet analysis code.

Requires the MolDuet analysis environment with RDKit 2024.03.4. Input paths
default to results/lamgen in the repository. Example:

  python baselines/lamgen/strain.py --analysis-dir analysis \
      --output /path/to/strain-results --workers 4

The source conformers are read without modification. Every chemically valid
attempt with a reconstructed conformer contributes one free conformer, regardless
of its Dock outcome. No protein, embedding, sampling or Dock calculation is run.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import zipfile

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir',type=Path,required=True,help='The analysis/ directory from the MolDuet source repository.')
    parser.add_argument('--source-dir',type=Path,default=Path(__file__).resolve().parents[2]/'results/lamgen')
    parser.add_argument('--output',type=Path,help='Separate directory for scientific rows and summaries.')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--validate-only',action='store_true',help='Check input coverage and coordinates without relaxation.')
    args=parser.parse_args()
    if args.workers<1:parser.error('--workers must be positive.')
    if not args.validate_only and args.output is None:parser.error('--output is required for recomputation.')
    if args.output is not None and args.output.resolve()==args.source_dir.resolve():parser.error('Choose an output directory distinct from the input directory.')
    analysis=args.analysis_dir.resolve()
    if not all((analysis/n).is_file() for n in ['native_strain.py','native_metrics.py']):parser.error('The specified analysis directory does not contain the scientific entry points.')
    sys.path.insert(0,str(analysis))
    from native_strain import calculate
    from native_metrics import strain_endpoints
    import numpy as np
    from rdkit import Chem,RDLogger,rdBase
    if rdBase.rdkitVersion!='2024.03.4':raise RuntimeError('RDKit 2024.03.4 is required.')
    RDLogger.DisableLog('rdApp.*')
    source=args.source_dir
    attempts=read(source/'LaMGen_attempts.json')
    selected=[r for r in attempts if r['chemical_valid'] and r['conformer_valid']]
    ids={r['id'] for r in selected}
    if len(ids)!=len(selected):raise ValueError('Repeated attempt identifiers.')
    tasks=[]
    with zipfile.ZipFile(source/'LaMGen_conformers.zip') as archive:
        members=archive.namelist()
        for row in selected:
            matches=[n for n in members if row['id'] in n and not n.endswith('/')]
            if len(matches)!=1:raise ValueError('Expected one original conformer for '+row['id'])
            raw=archive.read(matches[0]);molecule=Chem.Mol(raw)
            if molecule is None or molecule.GetNumConformers()!=1:raise ValueError('Invalid conformer object: '+row['id'])
            if not np.isfinite(molecule.GetConformer().GetPositions()).all():raise ValueError('Nonfinite coordinates: '+row['id'])
            tasks.append((row['id'],'free',raw))
    if args.validate_only:
        print('Prepared',len(tasks),'original conformers from',len(attempts),'scheduled attempts.')
        return
    if args.workers==1:
        results=[calculate(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results=list(pool.map(calculate,tasks,chunksize=4))
    rows,summary=strain_endpoints(results)
    args.output.mkdir(parents=True,exist_ok=True)
    write(args.output/'LaMGen_STRAIN_ROWS.json',rows)
    write(args.output/'LaMGen_STRAIN_SUMMARY.json',summary)
    write(args.output/'LaMGen_STRAIN_PROTOCOL.json',read(source/'LaMGen_STRAIN_PROTOCOL.json'))
    for s in summary:
        print(s['dataset'],'available',s['available'],'admitted',s['admitted'],'median',s['proxy_energy_per_heavy_atom'].get('median'))

if __name__=='__main__':
    main()
