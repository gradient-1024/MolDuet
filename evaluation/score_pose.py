"""Score an explicit PDBQT pose with the preserved raw/bounded-local method.

Full redocking is performed only when --dock is explicitly supplied.
"""
import argparse
import json
import math
import os
from pathlib import Path
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(variable, "1")
# Load RDKit's private Boost libraries before Vina 1.2.7 exports its own Boost
# symbols with RTLD_GLOBAL. Reversing this order aliases program_options::arg
# across the two wheels and can double-free its string during process shutdown.
from .pose_math import bounded, verify_reference
from vina import Vina


def score_modes(qt, receptor, center, output, dock_seed=None):
    """Independent scoring branches; a raw/local failure never gates Dock."""
    result={}
    def engine(seed):
        v=Vina(sf_name='vina',cpu=1,seed=seed,no_refine=False,verbosity=0)
        v.set_receptor(str(receptor));v.compute_vina_maps(center=center,box_size=[20,20,20])
        v.set_ligand_from_string(qt)
        return v
    try:
        v=engine(20261019);value=float(v.score()[0])
        if not math.isfinite(value):raise ValueError('Nonfinite raw score')
        result['raw']=value
    except Exception as exc:
        result['raw']=None;result['raw_error']=type(exc).__name__+': '+str(exc)
    try:
        v=engine(20261019);raw=float(v.score()[0])
        if not math.isfinite(raw):raise ValueError('Nonfinite local starting score')
        result['local']=bounded(v,qt,output,raw)
    except Exception as exc:
        result['local']=None;result['local_error']=type(exc).__name__+': '+str(exc)
    if dock_seed is not None:
        try:
            v=engine(dock_seed);v.dock(exhaustiveness=8,n_poses=9)
            value=float(v.energies(n_poses=9)[0,0])
            if not math.isfinite(value):raise ValueError('Nonfinite Dock score')
            result['Dock']=value
            (output/'dock.pdbqt').write_text(v.poses(n_poses=9))
        except Exception as exc:
            result['Dock']=None;result['Dock_error']=type(exc).__name__+': '+str(exc)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ligand",type=Path,required=True)
    p.add_argument("--receptor",type=Path,required=True)
    p.add_argument("--center",type=float,nargs=3,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--native-sdf",type=Path,
                   help="Portable original-pose SDF for coordinate verification")
    p.add_argument("--dock",action="store_true")
    p.add_argument("--dock-seed",type=int)
    args=p.parse_args()
    if args.dock and args.dock_seed is None:p.error("--dock requires the recorded --dock-seed")
    args.output.mkdir(parents=True,exist_ok=False)
    qt=args.ligand.read_text()
    result=dict(ligand=str(args.ligand),receptor=str(args.receptor),
                center=args.center,box_size=[20,20,20],cpu=1)
    if args.native_sdf:result["coordinate_check"]=verify_reference(qt,args.native_sdf)
    result.update(score_modes(qt,args.receptor,args.center,args.output,args.dock_seed if args.dock else None))
    (args.output/"SCORES.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k in ["raw","Dock"]}))


if __name__=="__main__":main()
