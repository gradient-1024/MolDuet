"""SimpleFusion generation using a published, fixed alignment transform."""
import argparse
import json
from pathlib import Path
import time


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('input','alignment','official','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--condition-id',required=True)
    p.add_argument('--samples',type=int,default=1)
    p.add_argument('--replicate-start',type=int,default=0)
    p.add_argument('--seed',type=int,default=202609260)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--reference-side',type=int,choices=(0,1),help='Override the archived canonical_reference_side')
    return p


def main():
    args=parser().parse_args()
    if args.samples<1 or args.replicate_start<0:raise ValueError('Invalid sample count or replicate index')
    for f in (args.input,args.alignment,args.official):
        if not f.is_file():raise FileNotFoundError(f)
    alignment=json.loads(args.alignment.read_text(encoding="utf-8"))
    if alignment['criterion']!='minimum max(rawDockA,rawDockB), stable index tie break':
        raise ValueError('Unexpected alignment selection protocol')
    ref=args.reference_side if args.reference_side is not None else alignment.get('canonical_reference_side')
    if ref not in (0,1):raise ValueError('Specify --reference-side for an alignment without canonical_reference_side')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'REQUEST.json').write_text(json.dumps({
        'input':str(args.input),'alignment':str(args.alignment),'official':str(args.official),
        'condition_id':args.condition_id,'samples':args.samples,'replicate_start':args.replicate_start,
        'seed':args.seed,'canonical_reference_side':ref,'automatic_resampling':False},indent=2))
    if not alignment['success']:
        for rep in range(args.replicate_start,args.replicate_start+args.samples):
            dest=args.output/f'replicate_{rep:04d}';dest.mkdir()
            (dest/'RESULT.json').write_text(json.dumps(dict(model='SimpleFusion',decoded=[False,False],
                raw_saved=False,error='Archived fixed-budget alignment failed'),indent=2))
        return
    import numpy as np
    import torch
    from dualflow.model import load_native
    from molduet.training import cpu_tree
    from simplefusion.model import SimpleFusion
    from simplefusion.sampling import sample_request
    from simplefusion.geometry import aligned_pockets,restore
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    native,*_=load_native(args.official);native.builder.n_workers=1
    model=SimpleFusion(native).to(device).eval()
    source=torch.load(args.input,map_location='cpu',weights_only=False)
    pockets,frame=aligned_pockets(source,alignment['transform_A_to_B'],device,ref)
    cache=model.pocket_cache(pockets);n=int(source['atom_count'])
    for rep in range(args.replicate_start,args.replicate_start+args.samples):
        dest=args.output/f'replicate_{rep:04d}';dest.mkdir();tick=time.perf_counter()
        raw=sample_request(model,pockets,[n],args.condition_id,rep,seed=args.seed,
                           already_canonical=True,steps=100,engineering=False,cache=cache)
        assert torch.equal(raw['coordinates'][0],raw['coordinates'][1])
        raw['coordinates']=restore(raw['coordinates'][0],frame)
        raw.update(coordinate_frame='original_global_targets_after_shared_alignment_inverse',
                   alignment_frame=frame,generation_seconds=time.perf_counter()-tick)
        torch.save(cpu_tree(raw),dest/'raw.pt')
        np.savez_compressed(dest/'heads.npz',**{k:(v[0,:n,:n] if k=='bonds' else v[0,:n]).detach().cpu().numpy() for k,v in raw['decoding_probabilities'].items()})
        decoded=[];g=raw['graph']
        for side,x in enumerate(raw['coordinates']):
            mol=model.native.builder.mols_from_tensors(x,g['atomics'],raw['mask'],
                bond_dists=g['bonds'],charge_dists=g['charges'],sanitise=False,valence_repair=False)[0]
            if mol is not None:(dest/f'branch_{side}.bin').write_bytes(mol.ToBinary())
            decoded.append(mol is not None)
        (dest/'RESULT.json').write_text(json.dumps(dict(model='SimpleFusion',decoded=decoded,
            raw_saved=True,atoms=n,generation_seconds=raw['generation_seconds']),indent=2))
        print(dest,flush=True)


if __name__=='__main__':main()
