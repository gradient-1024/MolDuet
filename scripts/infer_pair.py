"""Portable MolDuet inference from a benchmark pocket tensor pair.

Uses the preserved sampler, final EMA and original input-center restoration.
"""
import argparse
import json
from pathlib import Path
import time
import torch

import molduet
from molduet.behavior import behavior_record
from molduet.config import validate_config
from molduet.model import MolDuet
from molduet.sampling import sample_request
from molduet.training import cpu_tree
from molduet.inference_state import require_final_ema
from training_objective import LOSS_CONFIG
from dualflow.model import load_native
from dualflow.data import to_device


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--condition-id",required=True)
    p.add_argument("--samples",type=int,default=1)
    p.add_argument("--replicate-start",type=int,default=0)
    p.add_argument("--seed",type=int,default=202609260)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--checkpoint",type=Path,default=Path("checkpoints/MolDuet_ema.pt"))
    p.add_argument("--backbone-init",type=Path,default=Path("checkpoints/MolDuet_backbone_init.ckpt"))
    args=p.parse_args()
    if args.samples<1:raise ValueError("--samples must be positive")
    saved=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    config=validate_config(saved["config"])
    require_final_ema(saved,config,version=molduet.VERSION,behavior=behavior_record(),
                      loss_config=LOSS_CONFIG,purpose='molduet_training')
    device=torch.device(args.device)
    if device.type=="cuda":torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    native,*_=load_native(args.backbone_init);native.builder.n_workers=1
    model=MolDuet(native,**config["architecture"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(saved["ema"],strict=True)
    source=torch.load(args.input,map_location="cpu",weights_only=False)
    assert len(source["pockets"])==len(source["centers"])==2
    pockets=to_device(source["pockets"],device)
    n=int(source["atom_count"])
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"REQUEST.json").write_text(json.dumps({
        "input":str(args.input),"condition_id":args.condition_id,"samples":args.samples,
        "replicate_start":args.replicate_start,"seed":args.seed,"atoms":n,
        "automatic_resampling":False,"checkpoint":str(args.checkpoint)},indent=2))
    for rep in range(args.replicate_start,args.replicate_start+args.samples):
        dest=args.output/f"replicate_{rep:04d}";dest.mkdir()
        start=time.perf_counter()
        raw=sample_request(model,pockets,[n],args.condition_id,rep,seed=args.seed)
        raw["coordinates"]=[x+source["centers"][i].to(device)
                            for i,x in enumerate(raw["coordinates"])]
        raw["coordinate_frame"]="original_global_after_input_center_restore"
        raw["generation_seconds"]=time.perf_counter()-start
        torch.save(cpu_tree(raw),dest/"raw.pt")
        decoded=[]
        for i,x in enumerate(raw["coordinates"]):
            mol=model.native.builder.mols_from_tensors(
                x,raw["graph"]["atomics"],raw["mask"],
                bond_dists=raw["graph"]["bonds"],charge_dists=raw["graph"]["charges"],
                sanitise=False,valence_repair=False)[0]
            if mol is not None:(dest/f"branch_{i}.bin").write_bytes(mol.ToBinary())
            decoded.append(mol is not None)
        (dest/"RESULT.json").write_text(json.dumps(
            dict(decoded=decoded,raw_saved=True,atoms=n,
                 generation_seconds=raw["generation_seconds"]),indent=2))
        print(dest,decoded,flush=True)


if __name__=="__main__":main()
