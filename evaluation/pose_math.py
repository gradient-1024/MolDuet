"""Unchanged native-pose/bounded-local routines used in the final evaluation."""
from pathlib import Path
import math, os, tempfile
import numpy as np
from rdkit import Chem
RMSD_LIMIT = 1.0
MAX_ATOM_LIMIT = 2.0
MAX_STEPS = 20

def bind(p):
    p=Path(p);s=p.stat();return {'path':str(p),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}

def atoms(qt):
    result={}
    for line in qt.splitlines():
        if line.startswith('ENDMDL'):break
        if line.startswith(('ATOM  ','HETATM')):
            serial=int(line[6:11]);assert serial not in result
            result[serial]={'xyz':[float(line[30:38]),float(line[38:46]),float(line[46:54])],'type':line.split()[-1]}
    assert result
    return result

def heavy_serials(qt):return [k for k,v in atoms(qt).items() if v['type'] not in ('H','HD','HS')]

def displacement(initial,candidate,ids):
    a=atoms(initial);b=atoms(candidate);assert a.keys()==b.keys()
    assert all(a[i]['type']==b[i]['type'] for i in a)
    delta=np.array([b[i]['xyz'] for i in ids])-np.array([a[i]['xyz'] for i in ids])
    dist=np.linalg.norm(delta,axis=1)
    return float(np.sqrt(np.mean(dist**2))),float(dist.max())

def verify_original(qt,path):
    m=Chem.Mol(Path(path).read_bytes());assert m is not None
    xyz=m.GetConformer().GetPositions();mapping={};a=atoms(qt)
    for line in qt.splitlines():
        if line.startswith('REMARK INDEX MAP'):
            values=list(map(int,line.split()[3:]));assert len(values)%2==0
            mapping.update({values[j]-1:values[j+1] for j in range(0,len(values),2)})
    heavy=[x.GetIdx() for x in m.GetAtoms() if x.GetAtomicNum()>1]
    assert all(i in mapping and mapping[i] in a for i in heavy),'missing explicit original index map'
    error=float(np.max(np.abs(np.array([a[mapping[i]]['xyz'] for i in heavy])-xyz[heavy])))
    assert error<=0.000501,('native coordinates changed',error)
    return {'heavy_coordinate_max_error':error,'source':bind(path),'heavy_atoms':len(heavy)}

def verify_reference(qt,path):
    m=next(iter(Chem.SDMolSupplier(str(path),removeHs=False)));assert m is not None
    xyz=m.GetConformer().GetPositions();mapping={};a=atoms(qt)
    for line in qt.splitlines():
        if line.startswith('REMARK INDEX MAP'):
            values=list(map(int,line.split()[3:]));assert len(values)%2==0
            mapping.update({values[j]-1:values[j+1] for j in range(0,len(values),2)})
    heavy=[x.GetIdx() for x in m.GetAtoms() if x.GetAtomicNum()>1]
    assert all(i in mapping and mapping[i] in a for i in heavy),'missing explicit original index map'
    error=float(np.max(np.abs(np.array([a[mapping[i]]['xyz'] for i in heavy])-xyz[heavy])))
    assert error<=0.000501,('native coordinates changed',error)
    return {'heavy_coordinate_max_error':error,'source':bind(path),'heavy_atoms':len(heavy)}

def bounded(v,qt,dest,raw):
    """Monotone one-step BFGS updates inside a fixed original-pose envelope.

    This is a finite-budget bounded local-refinement endpoint, not a claim of
    convergence to the mathematical constrained minimum. Trial steps outside
    the envelope are rejected and the last feasible pose is retained.
    """
    ids=heavy_serials(qt);best=qt;energy=float(raw);accepted=0;trace=[];stop='step_budget'
    fd,name=tempfile.mkstemp(suffix='.pdbqt',prefix='molduet_local_');os.close(fd)
    try:
        for step in range(MAX_STEPS):
            v.set_ligand_from_string(best)
            v.optimize(max_steps=1)
            v.write_pose(name,overwrite=True)
            trial=Path(name).read_text();rmsd,maxatom=displacement(qt,trial,ids)
            entry={'step':step+1,'frame_rmsd':rmsd,'max_atom_displacement':maxatom}
            if rmsd>RMSD_LIMIT or maxatom>MAX_ATOM_LIMIT:
                entry['accepted']=False;trace.append(entry);stop='displacement_boundary';break
            # Report the score of the serialized pose that is actually retained.
            v.set_ligand_from_string(trial);value=float(v.score()[0]);assert math.isfinite(value)
            entry.update(score=value,accepted=value<energy-0.0005);trace.append(entry)
            if value>=energy-0.0005:stop='no_further_decrease';break
            best=trial;energy=value;accepted+=1
        dest.mkdir(parents=True,exist_ok=True);(dest/'local.pdbqt').write_text(best)
        rmsd,maxatom=displacement(qt,best,ids)
        assert rmsd<=RMSD_LIMIT and maxatom<=MAX_ATOM_LIMIT and energy<=raw
        v.set_ligand_from_string(best);check=float(v.score()[0]);assert abs(check-energy)<=0.001
        return {'success':True,'score':energy,'frame_rmsd':rmsd,'max_atom_displacement':maxatom,
          'accepted_steps':accepted,'attempted_steps':len(trace),'stop':stop,'trace':trace,
          'pose':str(dest/'local.pdbqt'),
          'rmsd_limit':RMSD_LIMIT,'max_atom_limit':MAX_ATOM_LIMIT,'max_steps':MAX_STEPS,
          'constrained_optimum_claimed':False,'randomization_used':False,'global_search_used':False}
    finally:
        Path(name).unlink(missing_ok=True)
