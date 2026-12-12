"""Frozen endpoints and transformations, independent streams, ST-local alignment."""
import torch
from dualflow.data import (make_interpolant, common_permutation, mol_batch, cpu_seed)
from dualflow.model import CATS, split_branches
from dualflow.joint_prior import correlate
from pocket_frame import pocket_frame, into_frame
from .rng import seed_for, isolated

def interpolate_pairs(interpolant, pairs, seed, *, single=False, fixed_time=None, noise_indices=None):
    priors, interps, times, orders = [],[],[],[]
    for position, pair in enumerate(pairs):
        i=position if noise_indices is None else noise_indices[position]
        if len(pair)!=2:
            raise ValueError('Need exactly two training endpoints')
        for key in ('atomics','charges','adjacency'):
            if not torch.equal(getattr(pair[0],key),getattr(pair[1],key)):
                raise ValueError('Mismatched paired ground truth '+key)
        with isolated(seed_for(seed,'prior',i)):
            p0,p1=[interpolant.prior_sampler.sample_molecule(len(pair[0]),symmetrize=True) for _ in range(2)]
        a,b=correlate(p0.coords,p1.coords)
        raw=[p0._copy_with(coords=a),p0._copy_with(coords=b)]
        if single:
            aligned=[common_permutation([p],[target]) for p,target in zip(raw,pair)]
            prior=[x[0][0] for x in aligned]; order=[x[1].tolist() for x in aligned]
        else:
            prior,order=common_permutation(raw,pair);order=order.tolist()
        with isolated(seed_for(seed,'time',i)):
            t=float(interpolant.time_dist.sample(())) if fixed_time is None else float(fixed_time)
        with isolated(seed_for(seed,'interpolation',i,0)):
            left=interpolant._interpolate_mol(prior[0],pair[0],t,t)
        with isolated(seed_for(seed,'interpolation',i,1)):
            if single:
                right=interpolant._interpolate_mol(prior[1],pair[1],t,t)
            else:
                mean=(1-t)*prior[1].coords+t*pair[1].coords
                right=left._copy_with(coords=mean+interpolant.noise_scheduler.sample_noise(mean,torch.tensor(t)))
        priors.extend(prior);interps.extend([left,right]);times.append(t);orders.append(order)
    t=torch.tensor(times)
    return priors,interps,t.repeat_interleave(2) if single else t,orders

class AblationCollate:
    def __init__(self,variant='F',training=True,fixed_time=.9):
        self.variant,self.training,self.fixed_time=variant,training,fixed_time

    def __call__(self,items):
        from flowr.scriptutil import complex_transform,_build_vocab,_build_vocab_charges
        from flowr.util.pocket import PocketComplexBatch
        from flowr.models.mol_builder import MolBuilder
        seed,step,kind=(items[0][k] for k in ('seed','step','kind'))
        if kind!='pair' or not all((x['seed'],x['step'],x['kind'])==(seed,step,kind) for x in items):
            raise ValueError('Ablation training/validation uses frozen paired endpoints')
        vocab,charges=_build_vocab(),_build_vocab_charges()
        builder=MolBuilder(vocab,charges,pocket_noise='fix',n_workers=1,ligand_valence_repair=False)
        systems=[complex_transform(c,vocab,charges,5,coord_std=1.,pocket_noise='fix') for item in items for c in item['complexes']]
        batch=PocketComplexBatch(systems)
        full={k:getattr(batch,'adjacency' if k=='bonds' else k)(state='holo') for k in
              ('coords','atomics','charges','bonds','atom_names','res_names','lig_mask','pocket_mask')}
        full['mask']=batch.mask
        full={k:v.float() if k in ('coords',*CATS) else v.long() for k,v in full.items()}
        ligand,pocket=builder.extract_ligand_from_complex(full),builder.extract_pocket_from_complex(full)
        frame=pocket_frame(pocket['coords'],pocket['mask'])
        ligand['coords']=into_frame(ligand['coords'],frame,ligand['mask'])
        pocket['coords']=into_frame(pocket['coords'],frame,pocket['mask'])
        targets=[s.ligand._copy_with(coords=ligand['coords'][i,:len(s.ligand)]) for i,s in enumerate(systems)]
        pairs=[targets[i:i+2] for i in range(0,len(targets),2)]
        count=1 if self.variant=='ST' else 2
        prior,interp,t,orders=interpolate_pairs(make_interpolant(self.training),pairs,seed,
            single=count==1,fixed_time=None if self.training else self.fixed_time,
            noise_indices=[x.get('noise_index',i) for i,x in enumerate(items)])
        result=dict(prior=split_branches(mol_batch(prior),count),data=split_branches(ligand,count),
                    interpolated=split_branches(mol_batch(interp),count),pockets=split_branches(pocket,count),
                    times=[t,t.clone(),torch.zeros_like(t)],step=step,kind=kind,
                    identities=[x['identity'] for x in items],records=[x['record_id'] for x in items],
                    permutations=orders,pair_count=len(items),endpoint_count=2*len(items))
        if count==2:
            for field in ('prior','data','interpolated'):
                for key in (*CATS,'mask'):
                    if not torch.equal(result[field][0][key],result[field][1][key]):
                        raise ValueError('Unshared chemistry at '+field+'/'+key)
        return result
