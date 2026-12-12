"""Small numerical tests; no data assets or official weights required."""
import os
from types import SimpleNamespace
import unittest
import torch
from torch import nn
from molduet.representation import GraphInitializer, SharedPrivateBlock, GraphFeatures
from molduet.head import SharedChemicalHead
from molduet.model import JointPrediction


class RepresentationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(812)
        self.device = torch.device(os.environ.get('MOLDUET_TEST_DEVICE', 'cpu'))
        d = self.device
        self.mask = torch.tensor([[1,1,1,1,0,0], [1,1,1,1,1,1]], device=d, dtype=torch.bool)
        self.h = torch.randn(2,2,6,24,device=d)
        self.e = torch.randn(2,2,6,6,12,device=d)
        self.x = torch.randn(2,2,6,3,device=d)
        self.chem = torch.randn(2,6,23,device=d)
        self.bonds = torch.randn(2,6,6,5,device=d)
        self.bonds = (self.bonds + self.bonds.transpose(1,2)) / 2
        self.time = torch.tensor([.1,.8],device=d)
        self.init = GraphInitializer(16,8).to(d)
        self.block = SharedPrivateBlock(24,12,16,8).to(d)
        # Test actual exchange, not just the zero-initialized identity function.
        for net in (self.block.node_read, self.block.edge_read):
            nn.init.normal_(net[-1].weight, std=.1)
        self.state = self.init(self.chem,self.bonds,self.time,self.mask)

    def call(self, h=None, e=None, x=None, state=None, mask=None):
        return self.block(self.state if state is None else state,
                          self.h if h is None else h, self.e if e is None else e,
                          self.x if x is None else x, self.mask if mask is None else mask)

    def close(self, a, b):
        torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5)

    def test_target_exchange_and_private_features_remain_different(self):
        z,h,e = self.call()
        zr,hr,er = self.call(self.h.flip(1),self.e.flip(1),self.x.flip(1))
        self.close(z.nodes,zr.nodes); self.close(z.edges,zr.edges)
        self.close(h.flip(1),hr); self.close(e.flip(1),er)
        self.assertGreater(float((h[:,0]-h[:,1]).abs().max()), .1)

    def test_independent_rigid_transforms(self):
        x=self.x.clone()
        for side in range(2):
            q,_=torch.linalg.qr(torch.randn(3,3,device=self.device))
            q[:,0]*=torch.linalg.det(q)
            x[:,side]=x[:,side]@q+torch.randn(3,device=self.device)*3
        z,h,e=self.call(); zr,hr,er=self.call(x=x)
        self.close(z.nodes,zr.nodes);self.close(z.edges,zr.edges)
        self.close(h,hr);self.close(e,er)

    def test_atom_permutation(self):
        p=torch.tensor([3,0,5,2,1,4],device=self.device)
        zp=self.init(self.chem[:,p],self.bonds[:,p][:,:,p],self.time,self.mask[:,p])
        z,h,e=self.call()
        zr,hr,er=self.call(self.h[:,:,p],self.e[:,:,p][:,:,:,p],self.x[:,:,p],zp,self.mask[:,p])
        self.close(zr.nodes,z.nodes[:,p]);self.close(zr.edges,z.edges[:,p][:,:,p])
        self.close(hr,h[:,:,p]);self.close(er,e[:,:,p][:,:,:,p])

    def test_padding_cannot_change_real_nodes_or_edges(self):
        h,e,x,c,b=[v.clone() for v in (self.h,self.e,self.x,self.chem,self.bonds)]
        h[0,:,4:]+=100;e[0,:,4:]+=100;e[0,:,:,4:]+=100;x[0,:,4:]+=100
        c[0,4:]+=100;b[0,4:]+=100;b[0,:,4:]+=100
        zp=self.init(c,b,self.time,self.mask)
        z,ho,eo=self.call();zr,hr,er=self.call(h,e,x,zp)
        self.close(z.nodes[0,:4],zr.nodes[0,:4]);self.close(z.edges[0,:4,:4],zr.edges[0,:4,:4])
        self.close(ho[0,:,:4],hr[0,:,:4]);self.close(eo[0,:,:4,:4],er[0,:,:4,:4])
        self.close(hr[0,:,4:],h[0,:,4:])

    def test_gradients_cross_pockets_through_shared_memory(self):
        h=self.h.clone().requires_grad_()
        z,updated,_=self.call(h=h)
        grad=torch.autograd.grad(updated[:,0].square().sum(),h)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad[:,1].abs().sum()),1e-6)
        next_block=SharedPrivateBlock(24,12,16,8,feedback=False).to(self.device)
        second=next_block(z,updated,self.e,self.x,self.mask)[0]
        zero=GraphFeatures(torch.zeros_like(z.nodes),torch.zeros_like(z.edges))
        reset=next_block(zero,updated,self.e,self.x,self.mask)[0]
        self.assertGreater(float((second.nodes-reset.nodes).abs().sum()),1e-3)

    def test_common_head_exchange_bond_symmetry_and_single_softmax(self):
        decoder=SimpleNamespace(atom_type_proj=nn.Linear(24,15),atom_charge_proj=nn.Linear(24,8),
                                bond_proj=nn.Linear(12,5),final_inv_norm=nn.LayerNorm(24))
        head=SharedChemicalHead(decoder,16,8).to(self.device)
        for net in (head.node_fusion,head.edge_fusion):
            nn.init.normal_(net[-1].weight,std=.1)
        result=head(self.state,self.h,self.e,self.mask)
        swapped=head(self.state,self.h.flip(1),self.e.flip(1),self.mask)
        for key in result:self.close(result[key],swapped[key])
        self.close(result['bonds'],result['bonds'].transpose(1,2))
        aux=[{k:torch.randn_like(v)*100 for k,v in result.items()} for _ in range(2)]
        joint=JointPrediction(result,[self.x[:,0],self.x[:,1]],aux,self.state)
        probabilities=joint.probabilities()
        for key in result:
            self.assertIs(probabilities[0][key],probabilities[1][key])
            self.close(probabilities[0][key],result[key].softmax(-1))
        grads=torch.autograd.grad(sum(v.square().sum() for v in result.values()),
                                  (self.state.nodes,self.state.edges))
        self.assertTrue(all(float(g.abs().sum())>0 for g in grads))

    def test_feedback_initialization_preserves_local_features(self):
        block=SharedPrivateBlock(24,12,16,8).to(self.device)
        _,h,e=block(self.state,self.h,self.e,self.x,self.mask)
        torch.testing.assert_close(h,self.h,atol=0,rtol=0)
        torch.testing.assert_close(e,self.e,atol=0,rtol=0)


if __name__=='__main__':
    unittest.main()
