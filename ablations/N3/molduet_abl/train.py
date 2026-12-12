"""Explicit invocation only; no scheduler submission, no automatic run chaining."""
import argparse
import json
import os
import socket
from pathlib import Path
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from dualflow.data import Pools,Records,planned_rows,to_device
from dualflow.model import load_native
from dualflow.train import EMA
from .model import MolDuet
from molduet_ablation.data import AblationCollate
from .config import validate_config
from molduet_ablation.rng import seed_for,isolated
from .training import make_stage,checkpoint,rng_state,restore_rng,check_gradients,cpu_tree
from training_objective import EXPECTED_TERMS

def write_json(path,value):
    path=Path(path);temp=path.with_suffix('.partial');temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)

def file_binding(path):
    p=Path(path);s=p.stat();return dict(path=str(p.resolve()),size=s.st_size,mtime_ns=s.st_mtime_ns)

@torch.no_grad()
def validation(model,pools,device,rank,world,limit=0):
    was=model.training;model.eval();records=Records(pools);reports={}
    try:
        for t in (.1,.5,.9):
            total=min(limit,len(pools.pairs)) if limit else len(pools.pairs)
            names=sorted(EXPECTED_TERMS)
            if model.objective.auxiliary_weight:
                names+=['aux-type-loss','aux-charge-loss','aux-bond-loss']
            sums=torch.zeros(2+len(names),device=device,dtype=torch.float64)
            for i in range(rank,total,world):
                item=records[('pair',i,1900000+i,0)]
                batch=to_device(AblationCollate('F',False,t)([item]),device)
                out=model(batch,use_self_condition=False)
                sums+=torch.tensor([float(out['loss']),1.]+[float(out['terms'][k]) for k in names],device=device,dtype=torch.float64)
            if world>1:dist.all_reduce(sums)
            reports[str(t)]=dict(records=int(sums[1]),loss=float(sums[0]/sums[1]),
                terms={k:float(sums[i+2]/sums[1]) for i,k in enumerate(names)},full_panel=total==len(pools.pairs))
    finally:model.train(was)
    return reports

@torch.no_grad()
def monitor(model,pools,device,rank,world,count,output,step):
    from dualflow.sample import chemistry_report
    from .sampling import sample_request
    records=Records(pools);selected=planned_rows(pools,'pair',0,9017,count);rows=[]
    for j in range(rank,count,world):
        item=records[('pair',selected[j],1900000+j,0)]
        b=to_device(AblationCollate('F',False)([item]),device)
        pockets=b['pockets']
        dest=output/f'monitor_{step}_{j}.pt'
        if dest.exists():result=torch.load(dest,map_location=device,weights_only=False)
        else:
            result=sample_request(model,pockets,b['data'][0]['mask'].sum(-1).tolist(),
                                  f'val_{selected[j]}',0,already_canonical=True)
            torch.save(cpu_tree(result),dest)
        q=chemistry_report(model,result,pockets)
        rows.append(dict(index=j,quality=q))
    all_rows=[None]*world
    if world>1:dist.all_gather_object(all_rows,rows)
    else:all_rows[0]=rows
    return [x for group in all_rows for x in group]

def run(args):
    config=validate_config(json.loads(Path(args.config).read_text(encoding='utf-8')))
    rank,world,local=[int(os.getenv(k,'0' if k!='WORLD_SIZE' else '1')) for k in ('RANK','WORLD_SIZE','LOCAL_RANK')]
    if not torch.cuda.is_available():raise RuntimeError('Formal runner requires CUDA; use integration tests for CPU engineering')
    if config['global_pair_batch']%world:raise ValueError('World size must divide global pair batch')
    local_batch=config['global_pair_batch']//world
    micro=args.micro_pairs or local_batch
    if local_batch%micro:raise ValueError('Microbatch must divide local pair batch')
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if world>1:dist.init_process_group('nccl')
    stage=args.stage;sc=config['stages'][stage];output=Path(args.output)
    if args.resume and args.init:raise ValueError('Choose resume or stage initialization')
    if rank==0:
        if output.exists() and not args.resume:raise FileExistsError('Use a fresh output directory')
        output.mkdir(parents=True,exist_ok=bool(args.resume))
    if world>1:dist.barrier()
    bindings=dict(official=file_binding(args.official),data=[file_binding(Path(args.data)/f) for f in
                      ('records.jsonl','pairs.jsonl','pairs_val_pretraining_clean.jsonl','splits.npz','val_pretraining_clean.npy')])
    saved=torch.load(args.resume or args.init,map_location='cpu',weights_only=False) if (args.resume or args.init) else None
    if saved and saved['bindings']!=bindings:raise ValueError('Data/official weight binding changed')
    with isolated(sc['seed'],device):
        native,*_=load_native(args.official);native.builder.n_workers=1
        model=MolDuet(native,**config['architecture']);model.to(device)
    optimizer,scheduler,ema,start=make_stage(model,config,stage,saved,resume=bool(args.resume),world=world,engineering=args.engineering_val)
    wrapped=DDP(model,device_ids=[local],find_unused_parameters=True,broadcast_buffers=False) if world>1 else model
    if not args.resume:ema=EMA(model,sc['ema_decay'])
    else:restore_rng(saved['rng'][rank])
    val=Pools(args.data,'val',clean=True)
    pools=val if args.engineering_val else Pools(args.data,'train');records=Records(pools)
    if not args.engineering_val and (len(pools.pairs),len(pools.groups['pair']),len(val.pairs))!=(12779,4721,206):
        raise ValueError('Unexpected training/validation pool')
    stop=sc['max_steps'] if args.stop_after is None else min(args.stop_after,sc['max_steps'])
    if args.engineering_val and not 1<=stop<=8:raise ValueError('Engineering CLI is VAL-only, at most 8 updates per stage')
    if stop<start:raise ValueError('Stop cursor precedes resume')
    def event(value):
        if rank==0:
            value=dict(value,unix_time=time.time())
            with (output/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(value,allow_nan=False)+'\n')
    def save(step):
        if args.engineering_val and world>1:
            # Bounded engineering only: verify exact state agreement, including
            # EMA, rather than inferring synchronization from similar losses.
            mismatches=torch.zeros((),device=device,dtype=torch.int64)
            for state in (model.state_dict(),ema.shadow):
                for value in state.values():
                    reference=value.detach().clone()
                    dist.broadcast(reference,src=0)
                    if not torch.equal(value,reference):mismatches+=1
            dist.all_reduce(mismatches)
            if int(mismatches):raise AssertionError('DDP model/EMA differ between ranks')
            event(dict(event='engineering_exact_rank_state_agreement',step=step,world=world,model_and_ema=True))
        states=[None]*world
        if world>1:dist.all_gather_object(states,rng_state())
        else:states[0]=rng_state()
        if rank==0:
            p=checkpoint(model,optimizer,scheduler,ema,config,stage,step,world=world,states=states,bindings=bindings)
            if args.engineering_val:p['purpose']='engineering_validation_only'
            tmp=output/'last.partial';torch.save(p,tmp);tmp.replace(output/'last.pt')
            if step%config['checkpoint_every']==0:
                retained=output/f'step_{step:06d}.pt'
                if retained.exists():raise FileExistsError('Checkpoint cursor already committed')
                # Hard link avoids copying multi-GB optimizer state; last.pt is
                # atomically replaced at the next update, never modified in place.
                os.link(output/'last.pt',retained)
        if world>1:dist.barrier()
    event(dict(event='start',config=config,stage=stage,start=start,world=world,local_pair_batch=local_batch,micro_pairs=micro,
               trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),bindings=bindings,
               host=socket.gethostname(),gpu=torch.cuda.get_device_name(device),engineering_only=args.engineering_val))
    run_started=time.perf_counter();completed=start
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(start,stop):
        stopping=torch.tensor(int((output/'STOP').exists()),device=device)
        if world>1:dist.all_reduce(stopping,op=dist.ReduceOp.MAX)
        if int(stopping):
            # A periodic checkpoint already commits this exact cursor.
            if step%config["checkpoint_every"] or not (output/"last.pt").exists():save(step)
            break
        tick=time.perf_counter();optimizer.zero_grad(set_to_none=True);losses=[];term_sums={}
        selected=planned_rows(pools,'pair',step,seed_for(sc['seed'],'data'),local_batch,rank,world)
        batch_seed=seed_for(sc['seed'],'prior',step)
        with isolated(seed_for(sc['seed'],'self_condition',step),device):use_sc=bool(torch.rand((),device=device)<.5)
        for offset in range(0,local_batch,micro):
            items=[]
            for pos,index in enumerate(selected[offset:offset+micro],start=rank*local_batch+offset):
                item=records[('pair',index,batch_seed,step)];item['noise_index']=pos;items.append(item)
            batch=to_device(AblationCollate('F')(items),device)
            with isolated(seed_for(sc['seed'],'forward',step,rank,offset),device):
                out=wrapped(batch,use_self_condition=use_sc)
            if not all(bool(torch.isfinite(v)) for v in out['terms'].values()):raise FloatingPointError('Non-finite loss term')
            (out['loss']*(micro/local_batch)).backward();losses.append(float(out['loss'].detach()))
            for k,v in out['terms'].items():term_sums[k]=term_sums.get(k,0.)+float(v.detach())*(micro/local_batch)
        grad=float(check_gradients(model,config['clip_grad']));optimizer.step();scheduler.step();ema.update(model)
        completed=step+1
        torch.cuda.synchronize(device);elapsed=time.perf_counter()-tick
        costs=[None]*world
        own=dict(rank=rank,update_wall_seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(device),
                 loss=sum(losses)/len(losses),terms=term_sums,gradient_norm=grad,
                 paired_rng=dict(stage_seed=sc['seed'],data_seed=seed_for(sc['seed'],'data'),
                     selected_rows=list(map(int,selected)),prior_seed=batch_seed,
                     self_condition_seed=seed_for(sc['seed'],'self_condition',step),
                     use_self_condition=use_sc,
                     forward_seeds=[seed_for(sc['seed'],'forward',step,rank,off) for off in range(0,local_batch,micro)]))
        if world>1:dist.all_gather_object(costs,own)
        else:costs[0]=own
        event(dict(event='update',step=step+1,loss=sum(x['loss'] for x in costs)/world,
                   terms={k:sum(x['terms'][k] for x in costs)/world for k in term_sums},gradient_norm=grad,
                   seconds=elapsed,lr_next=[g['lr'] for g in optimizer.param_groups],
                   peak_bytes=torch.cuda.max_memory_allocated(device),per_rank_costs=costs))
        if (step+1)%config['validate_every']==0:
            with ema.applied(model):report=validation(model,val,device,rank,world)
            event(dict(event='validation',step=step+1,report=report))
        if (step+1)%config['monitor_every']==0:
            with ema.applied(model):report=monitor(model,val,device,rank,world,config['monitoring_conditions'],output,step+1)
            event(dict(event='quality_observation_only',step=step+1,report=report))
        if (step+1)%config['checkpoint_every']==0 or step+1==stop:save(step+1)
    event(dict(event='stop',next_step=completed,wall_seconds=time.perf_counter()-run_started,
               worker_gpu_seconds=world*(time.perf_counter()-run_started),complete=completed==sc['max_steps']))
    if world>1:dist.destroy_process_group()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','output','official','data'):p.add_argument('--'+name,required=True)
    p.add_argument('--stage',type=int,choices=(0,1),required=True)
    p.add_argument('--init');p.add_argument('--resume');p.add_argument('--stop-after',type=int);p.add_argument('--micro-pairs',type=int)
    p.add_argument('--engineering-val',action='store_true',help='VAL-only bounded CLI check; checkpoints rejected by formal tools')
    run(p.parse_args())
if __name__=='__main__':main()
