"""Generate Unadapted samples with the original, unadapted FLOWR.ROOT checkpoint."""
import argparse
import json
from pathlib import Path
import time


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('input','official','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--condition-id',required=True)
    p.add_argument('--samples',type=int,default=1)
    p.add_argument('--replicate-start',type=int,default=0)
    p.add_argument('--direction',type=int,choices=(0,1),help='Default: replicate modulo 2')
    p.add_argument('--seed',type=int,default=202609260)
    p.add_argument('--device',default='cuda:0')
    return p


def main():
    args=parser().parse_args()
    if args.samples<1 or args.replicate_start<0:raise ValueError('Invalid sample count or replicate index')
    for f in (args.input,args.official):
        if not f.is_file():raise FileNotFoundError(f)
    import numpy as np
    import torch
    from pretrained_single import load_pretrained,sample_request
    from dualflow.data import to_device
    from molduet.training import cpu_tree
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=load_pretrained(args.official,device)
    source=torch.load(args.input,map_location='cpu',weights_only=False)
    if len(source['pockets'])!=2:raise ValueError('Expected a benchmark pair of pockets')
    n=int(source['atom_count'])
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'REQUEST.json').write_text(json.dumps({
        'model':'N2','input':str(args.input),'official':str(args.official),
        'condition_id':args.condition_id,'seed':args.seed,'samples':args.samples,
        'replicate_start':args.replicate_start,'direction':args.direction,
        'automatic_resampling':False},indent=2))
    for rep in range(args.replicate_start,args.replicate_start+args.samples):
        direction=rep%2 if args.direction is None else args.direction
        dest=args.output/f'replicate_{rep:04d}';dest.mkdir()
        tick=time.perf_counter()
        raw=sample_request(model,to_device([source['pockets'][direction]],device),[n],
            args.condition_id,rep,seed=args.seed,direction=direction,engineering=False)
        raw['coordinates']=[raw['coordinates'][0]+source['centers'][direction].to(device)]
        raw.update(variant='B6_pretrained',selected_prior_side=direction,
                   coordinate_frame='original_after_center_restore',
                   generation_seconds=time.perf_counter()-tick)
        torch.save(cpu_tree(raw),dest/'raw.pt')
        g=raw['graph']
        np.savez_compressed(dest/'heads.npz',**{k:(v[0,:n,:n] if k=='bonds' else v[0,:n]).detach().cpu().numpy() for k,v in raw['decoding_probabilities'].items()})
        mol=model.native.builder.mols_from_tensors(raw['coordinates'][0],g['atomics'],raw['mask'],
            bond_dists=g['bonds'],charge_dists=g['charges'],sanitise=False,valence_repair=False)[0]
        if mol is not None:(dest/'branch_0.bin').write_bytes(mol.ToBinary())
        (dest/'RESULT.json').write_text(json.dumps(dict(model='N2',decoded=[mol is not None],
            atoms=n,raw_saved=True,selected_prior_side=direction,generation_seconds=raw['generation_seconds']),indent=2))
        print(dest,flush=True)


if __name__=='__main__':main()
