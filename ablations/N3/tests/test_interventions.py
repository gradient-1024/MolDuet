"""Numerical intervention checks with nonzero read/fusion/gate parameters."""
from pathlib import Path
import sys
import os
import unittest
from types import SimpleNamespace
import torch
from torch import nn

P = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(P), os.environ.get('MOLDUET_ORIGINAL', str(P.parents[1]))]
from molduet_abl.representation import GraphInitializer, SharedPrivateBlock, pool_targets, VARIANTS, pair_mask, symmetric_edges
from molduet_abl.head import SharedChemicalHead
from molduet.representation import SharedPrivateBlock as OriginalBlock
from molduet.head import SharedChemicalHead as OriginalHead


class Interventions(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8001)
        self.mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        self.h, self.e, self.x = torch.randn(2, 2, 5, 24), torch.randn(2, 2, 5, 5, 12), torch.randn(2, 2, 5, 3)
        self.init = GraphInitializer(16, 8)
        self.c, self.b, self.t = torch.randn(2, 5, 23), torch.randn(2, 5, 5, 5), torch.tensor([.2, .7])
        self.z = self.init(self.c, self.b, self.t, self.mask)
        self.decoder = SimpleNamespace(atom_type_proj=nn.Linear(24,15), atom_charge_proj=nn.Linear(24,8), bond_proj=nn.Linear(12,5), final_inv_norm=nn.LayerNorm(24))

    def block(self, v='Full'):
        torch.manual_seed(9207)
        b = SharedPrivateBlock(24,12,16,8,variant=v)
        for name, p in b.named_parameters():
            if 'read.2' in name or 'gate' in name:
                nn.init.normal_(p, std=.13)
        return b

    def head(self, v='Full'):
        torch.manual_seed(9208)
        b = SharedChemicalHead(self.decoder,16,8,variant=v)
        for name, p in b.named_parameters():
            if 'fusion.2' in name:
                nn.init.normal_(p,std=.13)
        return b

    def call(self, b, h=None, e=None, x=None, z=None, mask=None):
        return b(self.z if z is None else z, self.h if h is None else h, self.e if e is None else e,
                 self.x if x is None else x, self.mask if mask is None else mask)

    def close(self,a,b):
        torch.testing.assert_close(a,b,atol=4e-5,rtol=4e-5)

    def test_parameter_names_shapes_initialization_and_rng_identical(self):
        for factory in (self.block,self.head):
            baseline=factory().state_dict(); rng=torch.get_rng_state()
            for v in [x for x in VARIANTS if x != "B7"]:
                obj=factory(v)
                self.assertEqual(list(baseline),list(obj.state_dict()))
                for k,x in obj.state_dict().items():self.assertTrue(torch.equal(x,baseline[k]),(v,k))
                self.assertTrue(torch.equal(torch.get_rng_state(),rng),v)

    def test_full_bitwise_equal_to_original_nonzero_block_and_head(self):
        b=self.block(); old=OriginalBlock(24,12,16,8); old.load_state_dict(b.state_dict())
        a,c=self.call(b),self.call(old)
        for x,y in ((a[0].nodes,c[0].nodes),(a[0].edges,c[0].edges),(a[1],c[1]),(a[2],c[2])):
            self.assertTrue(torch.equal(x,y))
        h=self.head(); oldh=OriginalHead(self.decoder,16,8);oldh.load_state_dict(h.state_dict())
        for k,x in h(self.z,self.h,self.e,self.mask).items():
            self.assertTrue(torch.equal(x,oldh(self.z,self.h,self.e,self.mask)[k]))

    def test_no_read_retains_nontrivial_write(self):
        b=self.block('B1')
        hooks=[getattr(b,n).register_forward_hook(lambda *args:self.fail('B1 executed feedback')) for n in ('node_read','edge_read','node_gate','edge_gate')]
        z,h,e=self.call(b)
        self.assertIs(h,self.h);self.assertIs(e,self.e)
        self.assertGreater(float((z.nodes-self.z.nodes).abs().sum()),.1)
        for hook in hooks:hook.remove()

    def test_pool_intervention_in_all_write_and_head_inputs(self):
        for v in ('B2','B3'):
            p=pool_targets(self.h,v);active=self.h.mean(1) if v=='B2' else (self.h[:,0]-self.h[:,1]).abs()
            self.assertTrue(torch.equal(p[...,:24] if v=='B2' else p[...,24:],active))
            self.assertEqual(int(torch.count_nonzero(p[...,24:] if v=='B2' else p[...,:24])),0)
            b=self.block(v);h=self.head(v);captured={}
            modules={'nw':b.shared_node_update,'ew':b.shared_edge_update,'nh':h.node_fusion,'eh':h.edge_fusion}
            hooks=[m.register_forward_pre_hook(lambda m,args,k=k:captured.update({k:args[0].detach().clone()})) for k,m in modules.items()]
            z,hn,en=self.call(b);h(z,hn,en,self.mask)
            for key,start,width in [('nw',16,16),('ew',8,8),('nh',16,24),('eh',8,12)]:
                lo=start+(width if v=='B2' else 0)
                self.assertEqual(int(torch.count_nonzero(captured[key][...,lo:lo+width])),0,(v,key))
            # Difference of graph endpoint atoms is intentionally retained.
            self.assertGreater(float(captured['ew'][...,-16:].abs().sum()),0)
            for hook in hooks:hook.remove()
            for net in (h.node_fusion,h.edge_fusion):
                nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
            baseline=h.node_norm(self.h.mean(1))
            self.close(h(self.z,self.h,self.e,self.mask)['atomics'],h.atom_head(baseline)*self.mask[...,None])

    def test_fixed_half_gate_and_shared_read_actual_increments(self):
        for v in ('B4','B5'):
            b=self.block(v);captured={};handles=[]
            for name in ('node_read','edge_read','node_gate','edge_gate'):
                handles.append(getattr(b,name).register_forward_hook(lambda m,args,out,k=name:captured.update({k:(args[0],out)})))
            z,h,e=self.call(b)
            if v=='B4':
                self.assertNotIn('node_gate',captured);self.assertNotIn('edge_gate',captured)
                self.close(h,self.h+.5*captured['node_read'][1]*self.mask[:,None,:,None])
                self.close(e,self.e+symmetric_edges(.5*captured['edge_read'][1])*pair_mask(self.mask)[:,None,...,None])
            else:
                for name,(inp,out) in captured.items():
                    self.assertEqual(inp.shape[1],1,name)
                    self.assertEqual(out.shape[1],1,name)
                self.close(h[:,0]-self.h[:,0],h[:,1]-self.h[:,1])
                self.assertGreater(float((h[:,0]-h[:,1]).abs().max()),.1)
            for h in handles:h.remove()

    def test_symmetry_rigid_transforms_padding_and_gradients_all_variants(self):
        xr=self.x.clone()
        for s in (0,1):
            q,_=torch.linalg.qr(torch.randn(3,3));q[:,0]*=torch.linalg.det(q)
            xr[:,s]=xr[:,s]@q+torch.randn(3)*4
        for v in [x for x in VARIANTS if x != "B7"]:
            b=self.block(v);hd=self.head(v);z,h,e=self.call(b)
            zr,hr,er=self.call(b,self.h.flip(1),self.e.flip(1),self.x.flip(1))
            for a,c in ((z.nodes,zr.nodes),(z.edges,zr.edges),(h.flip(1),hr),(e.flip(1),er)):self.close(a,c)
            zr,hr,er=self.call(b,x=xr)
            for a,c in ((z.nodes,zr.nodes),(z.edges,zr.edges),(h,hr),(e,er)):self.close(a,c)
            hp,ep,xp=[x.clone() for x in (self.h,self.e,self.x)]
            hp[0,:,3:]+=100;ep[0,:,3:]+=100;ep[0,:,:,3:]+=100;xp[0,:,3:]+=100
            zp,hp,ep=self.call(b,hp,ep,xp)
            self.close(z.nodes[0,:3],zp.nodes[0,:3]);self.close(h[0,:,:3],hp[0,:,:3]);self.close(e[0,:,:3,:3],ep[0,:,:3,:3])
            logits=hd(z,h,e,self.mask);swapped=hd(z,h.flip(1),e.flip(1),self.mask)
            for k in logits:self.close(logits[k],swapped[k])
            grads=torch.autograd.grad(sum(x.square().mean() for x in logits.values()),tuple(b.parameters())+tuple(hd.parameters()),allow_unused=True,retain_graph=True)
            self.assertTrue(all(g is None or torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g is not None and float(g.abs().sum())>0 for g in grads))


if __name__=='__main__':unittest.main()
