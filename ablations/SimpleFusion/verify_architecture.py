import argparse,copy,json,os,pathlib,time,traceback
import numpy as np,torch
from dualflow.model import load_native,interleave,split_branches,initial_condition,CATS
from simplefusion.model import SimpleFusion
from simplefusion.layer import pair_mean,mean_forward
from simplefusion.geometry import aligned_pockets,restore,transform
from simplefusion.sampling import draw_prior,sample_request
R=pathlib.Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf-8"))

def err(a,b):return float((a-b).abs().max())
def clone(x):return {k:v.clone() for k,v in x.items()}
def crop(p,n):return {k:(v[:,:n,:n].clone() if k=='bonds' else v[:,:n].clone()) for k,v in p.items()}
def rotated_source(s,gs):
 out=copy.deepcopy(s)
 for i,g in enumerate(gs):
  out['pockets'][i]['coords']=s['pockets'][i]['coords'].double()@g[:3,:3].T
  out['centers'][i]=transform(s['centers'][i].double(),g)
 return out
def rigid(seed):
 gen=torch.Generator().manual_seed(seed);r,_=torch.linalg.qr(torch.randn(3,3,generator=gen,dtype=torch.float64))
 if torch.linalg.det(r)<0:r[:,0]*=-1
 g=torch.eye(4,dtype=torch.float64);g[:3,:3]=r;g[:3,3]=torch.randn(3,generator=gen,dtype=torch.float64)*17;return g

def main():
 p=argparse.ArgumentParser(description='CPU architecture properties using explicit pretrained weights and published inputs')
 for name in ('official','input','alignment'):p.add_argument('--'+name,type=pathlib.Path,required=True)
 p.add_argument('--output',type=pathlib.Path)
 args=p.parse_args()
 torch.set_num_threads(2)
 torch.manual_seed(20261018)
 official=args.official
 native,*_=load_native(str(official));native.cpu().eval();native.builder.n_workers=1
 state={k:v.detach().clone() for k,v in native.state_dict().items()};params=sum(p.numel() for p in native.parameters())
 model=SimpleFusion(native).eval();assert sum(p.numel() for p in model.parameters())==params and not any(p.requires_grad for p in model.parameters())
 source=torch.load(args.input,map_location='cpu',weights_only=False)
 align=read(args.alignment);matrix=align['transform_A_to_B']
 ref=align['canonical_reference_side'];full,frame=aligned_pockets(source,matrix,'cpu',ref)
 # Full-frame covariance and target-swap tests use actual target pockets.
 g1,g2=rigid(11),rigid(12);m2=g2@torch.tensor(matrix,dtype=torch.float64)@torch.linalg.inv(g1)
 changed,frame2=aligned_pockets(rotated_source(source,[g1,g2]),m2,'cpu',ref)
 geometry_error=max(err(a['coords'],b['coords']) for a,b in zip(full,changed));assert geometry_error<2e-4,geometry_error
 sw=copy.deepcopy(source);sw['pockets']=sw['pockets'][::-1];sw['centers']=sw['centers'][::-1]
 swapped,sf=aligned_pockets(sw,torch.linalg.inv(torch.tensor(matrix,dtype=torch.float64)),'cpu',1-ref)
 swap_geometry=max(err(a['coords'],b['coords']) for a,b in zip(full,swapped[::-1]));assert swap_geometry<2e-4,swap_geometry
 x=torch.randn(1,6,3);orig=restore(x,frame);new=restore(x,frame2)
 restore_error=max(err(transform(orig[i].double(),g),new[i].double()) for i,g in enumerate([g1,g2]));assert restore_error<3e-5,restore_error
 pockets=[crop(p,16) for p in full];prior=draw_prior([6],2,'cpu');cond=initial_condition(prior);times=[torch.tensor([.4])]*3
 # Native duplicate-pocket identity: fusion must not rescale single-target updates.
 duplicated=[pockets[0],clone(pockets[0])]
 with torch.no_grad():
  baseline=native(prior[0],duplicated[0],times,cond_batch=cond[0],training=False)
  fused=model.predict_probabilities(prior,duplicated,times,cond)
 errors={k:err(fused[0][k],baseline[k].softmax(-1) if k in CATS else baseline[k]) for k in (*CATS,'coords')}
 assert max(errors.values())<2e-4,errors
 # Actual pretrained intermediate layer: scalar and coordinate means agree with
 # separately evaluated branch updates; geometry-dependent edges are recomputed.
 idx=next(i for i,l in enumerate(native.gen.ligand_dec.layers) if l.intermediate_coord_updates);layer=native.gen.ligand_dec.layers[idx];capt=[]
 handle=layer.register_forward_pre_hook(lambda mod,args,kw:capt.append((args,kw)),with_kwargs=True)
 with torch.no_grad():native(interleave(prior),interleave(pockets),[t.repeat_interleave(2) for t in times],cond_batch=interleave(cond),training=False)
 handle.remove();args,kw=capt[0]
 with torch.no_grad():
  plain=model._original[idx](*args,**kw);merged=mean_forward(layer,*args,**kw)
 layer_err=dict(invariant=err(merged[1],pair_mean(plain[1])),coordinate=err(merged[2],pair_mean(plain[2])),equivariant=err(merged[0],pair_mean(plain[0])))
 assert max(layer_err.values())<2e-4,layer_err
 assert err(merged[2][0],merged[2][1])<2e-5
 # Every actual decoder layer must retain shared ligand state; private contact
 # tensors must be geometrically refreshed using the merged coordinates.
 traces=[];handles=[]
 for i,l in enumerate(native.gen.ligand_dec.layers):
  def capture(mod,args,out,i=i):
   traces.append(dict(layer=i,invariant=err(out[1][0],out[1][1]),equivariant=err(out[0][0],out[0][1]),coordinate=err(out[2][0],out[2][1]),edge=err(out[3][0],out[3][1])))
  handles.append(l.register_forward_hook(capture))
 with torch.no_grad():a=model.predict_probabilities(prior,pockets,times,cond)
 for h in handles:h.remove()
 assert len(traces)==12 and all(max(v for k,v in t.items() if k!='layer')<2e-5 for t in traces),traces
 with torch.no_grad():
  b=model.predict_probabilities(prior,pockets[::-1],times,cond);cache=model.pocket_cache(pockets);c=model.predict_probabilities(prior,pockets,times,cond,cache)
 swap_err=max(err(a[0][k],b[0][k]) for k in (*CATS,'coords'));cache_err=max(err(a[0][k],c[0][k]) for k in (*CATS,'coords'));assert max(swap_err,cache_err)<2e-4,(swap_err,cache_err)
 perm=torch.tensor([3,0,5,1,4,2])
 def permute(d):return {k:(v[:,perm][:,:,perm] if k=='bonds' else v[:,perm]) for k,v in d.items()}
 with torch.no_grad():d=model.predict_probabilities([permute(p) for p in prior],pockets,times,[permute(p) for p in cond],cache)
 permutation_err=max(err(permute(a[0])[k],d[0][k]) for k in (*CATS,'coords'));assert permutation_err<2e-4,permutation_err
 # Full wrapper exercises prior, self-conditioning, cache and categorical draws.
 s1=sample_request(model,pockets,[6],'ENGINEERING_SIMPLEFUSION',0,already_canonical=True,steps=2,engineering=True,cache=cache)
 s2=sample_request(model,pockets,[6],'ENGINEERING_SIMPLEFUSION',0,already_canonical=True,steps=2,engineering=True)
 assert all(torch.equal(s1['graph'][k],s2['graph'][k]) for k in CATS)
 sampler_error=err(s1['coordinates'][0],s2['coordinates'][0]);assert sampler_error<2e-4
 assert torch.equal(s1['coordinates'][0],s1['coordinates'][1]) and s1['forward_calls']==3 and len(s1['seed_receipt']['integration_seeds'])==2
 assert all(t['shared_graph'] and t['symmetric_bonds'] and t['pad_atoms']==0 and t['pad_charges']==0 for t in s1['trajectory'])
 assert not model._active and all(torch.equal(v,native.state_dict()[k]) for k,v in state.items())
 out=dict(passed=True,time=time.time(),device='CPU',native_parameters=params,added_parameters=0,frozen_parameters=True,weights_unchanged=True,decoder_layers=12,duplicate_pocket_native_errors=errors,actual_layer_mean_errors=layer_err,layer_shared_state=traces,swap_error=swap_err,cache_error=cache_err,common_atom_permutation_error=permutation_err,independent_input_frame_error=geometry_error,swapped_alignment_frame_error=swap_geometry,global_restore_error=restore_error,sampler_cache_error=sampler_error,formal_sampling_started=False,quality_selection=False)
 if args.output:
  args.output.parent.mkdir(parents=True,exist_ok=True)
  with args.output.open('x') as f:json.dump(out,f,indent=2)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
