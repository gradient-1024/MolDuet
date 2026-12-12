"""Recompute molecular descriptors and diversity over all chemically valid outputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse,subprocess,sys,tempfile
from current_inputs import ROOT,read,save

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--inputs',type=Path,help='Default: ROOT/results/current/chemistry')
    p.add_argument('--archive',type=Path,help='Optional native molecular-object ZIP; members native/ID/side_0.bin')
    p.add_argument('--current-archive',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'results/reproduced_chemistry.json',help='JSON summary filename, or a new directory for every scientific output')
    a=p.parse_args();base=a.inputs or a.root/'results/current/chemistry'
    paths={'native-archive':a.archive or base/'native_molecules.zip','current-archive':a.current_archive or base/'current_molecules.zip','candidate-rows':a.root/'results/current/affinity/attempts.json','training':base/'training.json'}
    for value in paths.values():
        if not value.is_file():p.error(f'Missing {value}; extract current_metrics.zip')
    with tempfile.TemporaryDirectory(prefix='molduet-chemistry-') as temp:
        output=Path(temp) if a.output.suffix.lower()=='.json' else a.output
        if output==a.output and output.exists():p.error('--output directory must be new')
        command=[sys.executable,str(Path(__file__).with_name('chemical_metrics.py')),'--output',str(output)]
        for name,value in paths.items():command += ['--'+name,str(value)]
        subprocess.run(command,check=True)
        if output!=a.output:save(a.output,read(output/'summary.json'))
if __name__=='__main__':main()
