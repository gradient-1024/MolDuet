import unittest,sys,importlib.util,json
from pathlib import Path
from copy import deepcopy
import torch
from torch import nn
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from molduet_abl.model import MolDuet
from molduet_abl.pruning import project_legacy_state_for_equivalence,prune_b7
from molduet_abl.config import default_config
from molduet_abl.training import make_stage,checkpoint,restore_rng,check_gradients,require_checkpoint
from dualflow.model import initial_condition
from native_fixture import FixtureNative
L=P.parent/'N1'
spec=importlib.util.spec_from_file_location('legacy_unpruned_b7',L/'molduet_abl/__init__.py',submodule_search_locations=[str(L/'molduet_abl')]);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
from legacy_unpruned_b7.model import MolDuet as Legacy
from legacy_unpruned_b7 import representation as unpruned_representation,head as unpruned_head
# The published unpruned control supplies the independent dense reference.
# B7 replaces both pooling halves by zero without removing any parameters.
unpruned_representation.VARIANTS+=('B7',)
original_pool=unpruned_representation.pool_targets
def zero_pool_reference(x,variant='Full'):
 if variant=='B7':return torch.zeros_like(torch.cat((x.mean(1),x.mean(1)),-1))
 return original_pool(x,variant)
unpruned_representation.pool_targets=zero_pool_reference
unpruned_head.pool_targets=zero_pool_reference

def build(cls):
 torch.manual_seed(26101);m=cls(FixtureNative(),variant='B7');return m,torch.get_rng_state().clone()
def activate(m):
 torch.manual_seed(49717)
 with torch.no_grad():
  for name,p in m.named_parameters():
   if not name.startswith('native.') and ('read.2' in name or 'fusion.2' in name or 'gate' in name):nn.init.normal_(p,std=.02)
def batch(seed,n=4):
 torch.manual_seed(seed);mask=torch.ones(2,n,dtype=torch.bool);mask[0,-1]=False
 a=dict(atomics=torch.randn(2,n,15,dtype=torch.float64),charges=torch.randn(2,n,8,dtype=torch.float64),bonds=torch.randn(2,n,n,5,dtype=torch.float64),coords=torch.randn(2,n,3,dtype=torch.float64),mask=mask)
 b={k:v.clone() for k,v in a.items()};b['coords']=torch.randn_like(a['coords'])
 pockets=[dict(coords=torch.randn(2,5,3,dtype=torch.float64)),dict(coords=torch.randn(2,7,3,dtype=torch.float64)+2)]
 return [a,b],pockets,[torch.tensor([.13,.79],dtype=torch.float64)],initial_condition([a,b])
def proxy(out):return sum(x.square().mean() for x in out.shared.values())+sum(x.square().mean() for x in out.coordinates)

class PrunedB7(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_01_initialization_rng_bitwise_projection_counts_and_no_shared_deletion(self):
  old,a=build(Legacy);new,b=build(MolDuet);self.assertTrue(torch.equal(a,b))
  state=project_legacy_state_for_equivalence(new,old.state_dict(),engineering=True)
  for k,v in new.state_dict().items():self.assertTrue(torch.equal(v,state[k]),k)
  p=new._pruning_manifest;self.assertEqual(p['removed_numel'],1359104);self.assertEqual(len(p['slices']),10)
  self.assertEqual(sum(x.numel() for x in old.parameters())-sum(x.numel() for x in new.parameters()),1359104)
  self.assertTrue(all(len(x['shared_aliases'])==1 for x in p['removed']))
  for mode in ['adapter','tail']:
   old.set_trainable(mode);new.set_trainable(mode)
   self.assertEqual(sum(x.numel() for x in old.parameters() if x.requires_grad)-sum(x.numel() for x in new.parameters() if x.requires_grad),1359104)
 def test_02_multi_input_forward_loss_effective_gradients_and_dead_path_proof(self):
  old,_=build(Legacy);new,_=build(MolDuet);activate(old);old=old.double();new=new.double()
  new.load_state_dict(project_legacy_state_for_equivalence(new,old.state_dict(),engineering=True));manifest=new._pruning_manifest
  coverage={name:False for name,p in new.named_parameters() if not name.startswith('native.')}
  for seed,n in [(11,3),(23,4),(37,5),(49,6)]:
   old.zero_grad(set_to_none=True);new.zero_grad(set_to_none=True);inputs=batch(seed,n)
   a=old.predict_joint(*inputs);b=new.predict_joint(*inputs)
   for x,y in list(zip(a.coordinates,b.coordinates))+[(a.shared[k],b.shared[k]) for k in a.shared]:torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
   la,lb=proxy(a),proxy(b);torch.testing.assert_close(la,lb,rtol=1e-9,atol=1e-10);la.backward();lb.backward()
   oldp=dict(old.named_parameters())
   for name,p in new.named_parameters():
    g=oldp[name].grad
    if g is None:self.assertIsNone(p.grad);continue
    if name in manifest['slices']:g=g[:,manifest['slices'][name]]
    torch.testing.assert_close(p.grad,g,rtol=2e-8,atol=2e-10)
    if name in coverage:coverage[name]|=bool(p.grad.abs().sum()>0)
   for r in manifest['removed']:
    g=oldp[r['name']].grad
    if r['mode']=='whole_parameter':self.assertIsNone(g,r['name'])
    else:self.assertEqual(torch.count_nonzero(g[:,r['removed_columns']]).item(),0,r['name'])
   self.assertIsNone(new._context)
  self.assertTrue(all(coverage.values()),[k for k,v in coverage.items() if not v])
 def test_03_bias_residual_gate_and_target_conditioning_retained(self):
  m,_=build(MolDuet);activate(m);m=m.double();data=batch(91);a=m.predict_joint(*data)
  changed=deepcopy(data);changed[1][0]['coords']+=3;b=m.predict_joint(*changed)
  self.assertGreater((a.shared['atomics']-b.shared['atomics']).abs().sum().item(),1e-8)
  names=dict(m.named_parameters())
  for i in range(3):
   for stem in ['node_norm','edge_norm','node_read','edge_read','node_gate','edge_gate']:self.assertTrue(any(k.startswith(f'exchanges.{i}.{stem}.') for k in names))
  for r in m._pruning_manifest['removed']:
   if r['mode']=='input_columns':self.assertIn(r['bias_retained'],names)
  self.assertFalse(hasattr(m.final_write,'node_norm'));self.assertFalse(hasattr(m.final_write,'edge_norm'))
 def test_04_optimizer_checkpoint_ema_exact_next_update_and_legacy_rejection(self):
  m,_=build(MolDuet);activate(m);m=m.double();cfg=default_config();cfg['architecture']['variant']='B7'
  for x in cfg['stages']:x.update(max_steps=4,warmup_steps=1)
  opt,sched,ema,_=make_stage(m,cfg,0,engineering=True)
  data=batch(101)
  def update():
   opt.zero_grad(set_to_none=True);loss=proxy(m.predict_joint(*data));loss.backward();check_gradients(m);opt.step();sched.step();ema.update(m)
  update();saved=checkpoint(m,opt,sched,ema,cfg,0,1);saved['purpose']='engineering_validation_only';update();expected=deepcopy(m.state_dict());expected_ema=deepcopy(ema.shadow)
  opt,sched,ema,cursor=make_stage(m,cfg,0,saved,resume=True,engineering=True);restore_rng(saved['rng'][0]);self.assertEqual(cursor,1);update()
  for k,v in m.state_dict().items():self.assertTrue(torch.equal(v,expected[k]),k);self.assertTrue(torch.equal(ema.shadow[k],expected_ema[k]),k)
  ids=[id(p) for g in opt.param_groups for p in g['params']];self.assertEqual(len(ids),len(set(ids)));self.assertEqual(set(ids),{id(p) for p in m.parameters() if p.requires_grad})
  bad=deepcopy(saved);bad['format']='molduet-2.0-b7-zero-mean-diff-r1'
  with self.assertRaises(ValueError):require_checkpoint(bad,cfg,0,resume=True,engineering=True)
  with self.assertRaises(ValueError):require_checkpoint(saved,cfg,0,resume=True,engineering=False)
  with self.assertRaises(ValueError):project_legacy_state_for_equivalence(m,m.state_dict())
 def test_05_full_control_unchanged_and_frozen_recipe_seed_identity(self):
  torch.manual_seed(31);old=Legacy(FixtureNative(),variant='Full');rng=torch.get_rng_state().clone()
  torch.manual_seed(31);new=MolDuet(FixtureNative(),variant='Full');self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  for k,v in old.state_dict().items():self.assertTrue(torch.equal(v,new.state_dict()[k]),k)
  cfg=json.loads((P/'configs/S0_B7.json').read_bytes());base=json.loads((P.parent/'N1/configs/S0_B1.json').read_bytes());cfg.update(version=base['version'],run_id=base['run_id']);base['architecture']['variant']='Full';cfg['architecture']['variant']='Full';self.assertEqual(cfg,base)
  self.assertEqual([x['seed'] for x in cfg['stages']],[26101,27101]);self.assertEqual(cfg['common_eval_seed'],202609260)
if __name__=='__main__':unittest.main()
