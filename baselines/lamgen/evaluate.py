"""Evaluate LaMGen free conformers with the benchmark receptors and Vina settings."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from analysis.dock_acceptance import accepted_dual_score
from generate import write_json


def environment():
    from rdkit import rdBase
    from openbabel import openbabel
    import AutoDockTools
    from vina import Vina
    if rdBase.rdkitVersion != '2024.03.4' or importlib.metadata.version('vina') != '1.2.7':
        raise RuntimeError('Use RDKit 2024.03.4 and Vina 1.2.7')
    if openbabel.OBReleaseVersion() != '3.1.0':
        raise RuntimeError('Use OpenBabel 3.1.0')
    script = Path(AutoDockTools.__file__).parent/'Utilities24/prepare_ligand4.py'
    if not script.is_file(): raise FileNotFoundError(script)
    return script


def chemical_valid(mol):
    from rdkit import Chem
    if mol is None or mol.GetNumAtoms() == 0: return False
    try:
        Chem.SanitizeMol(mol)
    except Chem.rdchem.MolSanitizeException:
        return False
    return len(Chem.GetMolFrags(mol)) == 1 and not any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())


def prepare_ligand(mol, dest):
    from rdkit import Chem
    from openbabel import openbabel as ob
    dest.mkdir(parents=True, exist_ok=True)
    Chem.MolToMolFile(mol, str(dest/'input.sdf'))
    conversion = ob.OBConversion()
    conversion.SetInAndOutFormats('sdf', 'mol2')
    obj = ob.OBMol()
    if not conversion.ReadFile(obj, str(dest/'input.sdf')):
        raise RuntimeError('OpenBabel SDF read failed')
    if not conversion.WriteFile(obj, str(dest/'input.mol2')):
        raise RuntimeError('OpenBabel MOL2 write failed')
    conversion.CloseOutFile()
    run = subprocess.run([sys.executable, str(environment()), '-l', str(dest/'input.mol2'),
                          '-A', 'hydrogens', '-o', str(dest/'input.pdbqt')],
                         cwd=dest, capture_output=True, text=True)
    if run.returncode or not (dest/'input.pdbqt').is_file():
        raise RuntimeError('AutoDockTools ligand preparation failed: '+run.stderr[-1000:])


def dock_side(task, side, manifest, root, dest):
    from vina import Vina
    receptor = manifest['receptors'][task['receptors'][side]]
    v = Vina(sf_name='vina', seed=task['dock_seeds'][side], cpu=1, verbosity=0)
    v.set_receptor(str(root/receptor['pdbqt']))
    v.set_ligand_from_file(str(dest/'input.pdbqt'))
    v.compute_vina_maps(center=receptor['center'], box_size=[20,20,20])
    v.dock(exhaustiveness=8, n_poses=9)
    energies = v.energies(n_poses=9)
    if not len(energies) or any(not math.isfinite(float(x)) for row in energies for x in row):
        raise RuntimeError('Vina returned no finite poses')
    score = float(energies[0][0])
    if score != min(float(x[0]) for x in energies): raise RuntimeError('Pose ordering mismatch')
    write_json(dest/'ENERGIES.json', dict(energies=energies.tolist(), best_affinity=score))
    (dest/'dock.pdbqt').write_text(v.poses(n_poses=9), encoding='utf-8')
    return dict(success=True, vina_dock_raw=score, seed=task['dock_seeds'][side],
                receptor=receptor['pdbqt'], center=receptor['center'], box_size=[20,20,20],
                exhaustiveness=8, n_poses=9, cpu=1,
                ligand_preparation='SDF -> OpenBabel MOL2 -> AutoDockTools -A hydrogens')


def evaluate_one(task, *, manifest, root, generation, output):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    folder = generation/'attempts'/task['id']
    dest = output/'attempts'/task['id']
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f'Output already exists: {dest}')
    dest.mkdir(parents=True, exist_ok=True)
    graph_file = folder/'graph.rdkit.bin'
    graph = Chem.Mol(graph_file.read_bytes()) if graph_file.is_file() else None
    valid = chemical_valid(graph)
    refs = [manifest['references'][k]['score'] for k in task['receptors']]
    row = {k:task[k] for k in ['id','model','dataset','pair','replicate','receptors','dock_seeds']}
    row.update(chemical_valid=valid, scores=[None,None], reference_scores=refs,
               reference_complete=True, evaluation_population='all_scheduled_generation_attempts',
               candidate_policy='LaMGen_free_conformer', first_failure=None)
    conformer = folder/'free_conformer.rdkit.bin'
    if not valid:
        row['first_failure'] = 'chemical_reconstruction'
    elif not conformer.is_file():
        row['first_failure'] = 'conformer_reconstruction'
    else:
        mol = Chem.Mol(conformer.read_bytes())
        if mol is None or mol.GetNumConformers() != 1:
            raise ValueError('Invalid saved free conformer')
        if Chem.MolToSmiles(mol, isomericSmiles=True) != Chem.MolToSmiles(graph, isomericSmiles=True):
            raise ValueError('Free conformer and generated graph differ')
        for side in (0,1):
            target = dest/f'side_{side}'
            try:
                prepare_ligand(mol,target)
                record = dock_side(task,side,manifest,root,target)
                row['scores'][side] = record['vina_dock_raw']
            except Exception as error:
                record = dict(success=False, error=f'{type(error).__name__}: {error}')
                row['first_failure'] = 'preparation_or_docking'
            write_json(target/'DOCKING.json',record)
    row['raw_dual_Dock'] = valid and all(isinstance(x,(int,float)) and math.isfinite(x) for x in row['scores'])
    row['raw_MaxVina'] = max(row['scores']) if row['raw_dual_Dock'] else None
    row['dual_Dock'] = valid and accepted_dual_score(row['scores'])
    row['MaxVina'] = row['raw_MaxVina'] if row['dual_Dock'] else None
    if row['raw_dual_Dock'] and not row['dual_Dock']: row['first_failure'] = 'score_above_upper_bound'
    row['DHA'] = bool(row['dual_Dock'] and all(s < r for s,r in zip(row['scores'],refs)))
    write_json(dest/'RESULT.json',row)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=REPOSITORY)
    p.add_argument('--manifest',type=Path,default=REPOSITORY/'data/lamgen/evaluation.json')
    p.add_argument('--generation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--limit',type=int)
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args()
    if a.workers < 1 or (a.limit is not None and a.limit <= 0): p.error('Use positive workers/limit')
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    environment()
    manifest=json.loads(a.manifest.read_text()); tasks=manifest['tasks']
    if a.limit is not None: tasks=tasks[:a.limit]
    for t in tasks:
        if not (a.generation/'attempts'/t['id']/'result.json').is_file():
            raise FileNotFoundError(f'Missing completed generation output: {t["id"]}')
        for receptor in t['receptors']:
            if not (a.root/manifest['receptors'][receptor]['pdbqt']).is_file():
                raise FileNotFoundError(receptor)
            if not math.isfinite(manifest['references'][receptor]['score']):
                raise ValueError('Non-finite reference score')
    if a.validate_only:
        print(f'{len(tasks)} requests; environment and prepared receptor inputs available')
        return
    if a.output.exists() and any(a.output.iterdir()): p.error('Use a new output directory')
    a.output.mkdir(parents=True,exist_ok=True)
    run=partial(evaluate_one,manifest=manifest,root=a.root.resolve(),
                generation=a.generation.resolve(),output=a.output.resolve())
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(run,tasks,chunksize=1))
    write_json(a.output/'attempts.json',rows)
    print(f'Evaluated {len(rows)} attempts')

if __name__=='__main__': main()
