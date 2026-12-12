"""Run the preserved source using explicit repository-local module paths."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from molduet.naming import ablation_directory
p = argparse.ArgumentParser(add_help=False)
p.add_argument("--ablation", type=ablation_directory, choices=["N1", "N2", "N3", "N4", "SimpleFusion"], metavar="NAME")
args, command = p.parse_known_args()
if not command:
    raise SystemExit("Supply a script or -m module, optionally --ablation Write-only/Unadapted/No-pooling/End-fusion/SimpleFusion")
selected = ROOT / "ablations" / args.ablation if args.ablation else ROOT
paths = [selected, selected/"vendor", selected/"vendor/r3",
         selected/"vendor/r3/design", ROOT, ROOT/"vendor", ROOT/"vendor/r3",
         ROOT/"vendor/r3/design", ROOT/"upstream/flowr_root"]
env = dict(os.environ)
env.update(MOLDUET_UPSTREAM=str(ROOT/"upstream/flowr_root"),
           PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           PYTHONPATH=os.pathsep.join(map(str, paths)))
raise SystemExit(subprocess.call([sys.executable, "-B", *command], env=env, cwd=ROOT))
