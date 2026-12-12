import unittest
import torch
from molduet.model import JointPrediction
from molduet.objective import JointObjective
from training_objective import EXPECTED_TERMS


class ReferenceLoss:
    """Analytic stand-in to test weighting, not native geometric formulas."""
    def __init__(self, **kwargs):pass
    def compute_type_loss(self,data,predicted,mask):return predicted['atomics'].square().mean()
    def compute_charge_loss(self,data,predicted,mask):return 2*predicted['charges'].square().mean()
    def compute_bond_loss(self,data,predicted,mask):return 3*predicted['bonds'].square().mean()
    def compute_losses(self,data,interp,predicted,**kwargs):
        terms={k:(predicted['coords']-data['coords']).square().mean() for k in EXPECTED_TERMS}
        for key,method in [('type-loss',self.compute_type_loss),('charge-loss',self.compute_charge_loss),('bond-loss',self.compute_bond_loss)]:
            terms[key]=method(data,predicted,data['mask'])
        return terms


class ObjectiveTests(unittest.TestCase):
    def test_chemical_objective_once_geometry_mean_and_auxiliary_weight(self):
        common={k:torch.full((2,3),2.,requires_grad=True) for k in ('atomics','charges','bonds')}
        aux=[{k:torch.full((2,3),3.,requires_grad=True) for k in common} for _ in range(2)]
        pred=JointPrediction(common,[torch.ones(2,3),torch.full((2,3),3.)],aux,None)
        data=[dict(coords=torch.zeros(2,3),mask=torch.ones(2,3),
                   **{k:torch.zeros(2,3) for k in common}) for _ in range(2)]
        batch=dict(data=data,interpolated=[{},{}],prior=[{},{}],pockets=[{},{}],times=None)
        out=JointObjective(ReferenceLoss,.1)(pred,batch)
        self.assertAlmostEqual(float(out['terms']['type-loss']),4.)
        self.assertAlmostEqual(float(out['terms']['coord-loss']),5.)
        self.assertAlmostEqual(float(out['terms']['aux-type-loss']),.9,places=6)
        out['loss'].backward()
        self.assertTrue(all(v.grad is not None for v in common.values()))
        self.assertTrue(all(v.grad is not None for branch in aux for v in branch.values()))
        plain=JointObjective(ReferenceLoss,0.)(pred,batch)
        self.assertEqual(set(plain['terms']),set(EXPECTED_TERMS))


if __name__=='__main__':unittest.main()
