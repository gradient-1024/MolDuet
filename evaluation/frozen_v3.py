"""Frozen native-conformer V3 ligand preparation and independent Vina Dock.
No stereo completeness, conformer-quality or previous scoring success gate.
The optional Vina optimize diagnostic is separate from bounded local minimization.
Original heavy-atom coordinates, graph and formal charges must be preserved.
Scientific evaluation results and operations/audit records are separate.
"""
import argparse,json,pathlib,time
import numpy as np
from rdkit import Chem,rdBase
from importlib import metadata

def check_environment():
 expected={'rdkit':'2024.3.4','numpy':'1.26.4','meeko':'0.5.1','vina':'1.2.7'}
 actual={k:metadata.version(k) for k in expected}
 if actual!=expected:raise RuntimeError(('Frozen V3 environment mismatch',actual,expected))
 return actual

def prepare_ligand(mol, dest):
 from meeko import MoleculePreparation,PDBQTWriterLegacy
 dest=pathlib.Path(dest);dest.mkdir(parents=True,exist_ok=True)
 original=mol.GetConformer().GetPositions().copy()
 m=Chem.AddHs(Chem.Mol(mol),addCoords=True)
 assert np.array_equal(original,m.GetConformer().GetPositions()[:len(original)])
 Chem.MolToMolFile(m,str(dest/'input.sdf'))
 setup=MoleculePreparation(rigid_macrocycles=True).prepare(m)
 if len(setup)!=1:raise RuntimeError('Meeko did not produce one ligand setup')
 text,ok,error=PDBQTWriterLegacy.write_string(setup[0],add_index_map=True)
 if not ok:raise RuntimeError(error)
 (dest/'input.pdbqt').write_text(text)
 return 'RDKit AddHs(addCoords=True) -> Meeko rigid_macrocycles=True; original coordinates; no stereo gate'
def read(p):
    return json.loads(pathlib.Path(p).read_text())

def dump(p, value):
    p = pathlib.Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + '.partial')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(p)

def dock_side(task, side, manifest, dest):
    from vina import Vina
    preparation = manifest['receptors'][task['receptors'][side]]
    receptor = pathlib.Path(manifest['input_root'])/preparation['pdbqt']
    seed = task['dock_seeds'][side]
    def engine():
        v=Vina(sf_name='vina',seed=seed,cpu=1,verbosity=0)
        v.set_receptor(str(receptor)); v.set_ligand_from_file(str(dest/'input.pdbqt'))
        v.compute_vina_maps(center=preparation['center'],box_size=[20,20,20])
        return v
    out=dict(success=False, seed=seed, exhaustiveness=8, n_poses=9, cpu=1,
             receptor=preparation['pdbqt'], center=preparation['center'],
             box_size=[20,20,20], docking_calls=0)
    if task['model']=='DualDiff':
        # Each mode starts from the prepared original input. A score/minimize
        # failure never becomes an added prerequisite for the independent Dock.
        for mode in ['score_only','minimize']:
            try:
                v=engine(); energy=v.score() if mode=='score_only' else v.optimize()
                out[mode]=float(energy[0]); del v
            except Exception as error:
                out[mode]=None; out[mode+'_error']=str(error)
    start=time.monotonic()
    try:
        assert not (dest/'DOCK_STARTED.json').exists(), 'search already started; operator review required'
        v=engine()
        dump(dest/'DOCK_STARTED.json',dict(seed=seed,exhaustiveness=8,n_poses=9,unix=time.time()))
        out['docking_calls']=1
        v.dock(exhaustiveness=8,n_poses=9)
        energies=v.energies(n_poses=9)
        if len(energies)==0 or not np.isfinite(energies).all():
            raise RuntimeError('Vina returned no finite scores')
        score=float(energies[0][0])
        assert score==min(float(e[0]) for e in energies)
        dump(dest/'ENERGIES.json',dict(energies=energies.tolist(),best_affinity=score))
        (dest/'dock.pdbqt').write_text(v.poses(n_poses=9))
        out.update(success=True,vina_dock_raw=score)
    except Exception as error:
        out['error']=f'{type(error).__name__}: {error}'
    out['seconds']=time.monotonic()-start
    dump(dest/'DOCKING.json',out)
    return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--molecule',type=pathlib.Path,required=True);p.add_argument('--manifest',type=pathlib.Path,required=True);p.add_argument('--input-root',type=pathlib.Path,required=True);p.add_argument('--attempt',required=True);p.add_argument('--side',type=int,choices=[0,1],required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--prepare-only',action='store_true')
 a=p.parse_args();check_environment()
 if a.output.exists():raise FileExistsError('New output directory required; no automatic redocking')
 manifest=read(a.manifest);manifest['input_root']=str(a.input_root.resolve())
 task=next(t for t in manifest['tasks'] if t['id']==a.attempt)
 # Internal route marker requests independent score/minimize diagnostics only.
 # It does not rename the actual method, which remains in attempt metadata.
 task=dict(task,model='DualDiff')
 mol=Chem.Mol(a.molecule.read_bytes());Chem.SanitizeMol(mol)
 if len(Chem.GetMolFrags(mol))!=1:raise ValueError('Disconnected chemical graph')
 if not np.isfinite(mol.GetConformer().GetPositions()).all():raise ValueError('Nonfinite coordinates')
 prepare_ligand(mol,a.output)
 if not a.prepare_only:dock_side(task,a.side,manifest,a.output)
if __name__=='__main__':main()
