"""Reconstruct all saved LaMGen token outputs on CPU."""
import argparse, json
from pathlib import Path
from generate import decode_attempt, write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True,help='Folder containing attempts/ID/raw.json')
    p.add_argument('--official-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from rdkit import RDLogger,rdBase
    if rdBase.rdkitVersion != '2024.03.4': raise RuntimeError('Use RDKit 2024.03.4')
    RDLogger.DisableLog('rdApp.*')
    files=sorted((a.raw/'attempts').glob('*/raw.json'))
    if not files: p.error('No raw outputs found')
    if a.output.exists() and any(a.output.iterdir()): p.error('Use a new output directory')
    for f in files:
        raw=json.loads(f.read_text());row=raw['attempt']
        if row['attempt_id']!=f.parent.name: raise ValueError('Attempt ID mismatch')
        dest=a.output/'attempts'/row['attempt_id'];dest.mkdir(parents=True,exist_ok=True)
        result=decode_attempt(raw,row['seed'],a.official_root.resolve(),dest)
        write_json(dest/'result.json',result)
    print(f'Reconstructed {len(files)} attempts')

if __name__ == '__main__': main()
