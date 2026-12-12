"""Explicit global A -> B -> common-origin transforms, without label coordinates."""
import torch

def transform(x,m):
    return x@m[:3,:3].T+m[:3,3]

def aligned_pockets(source,matrix,device,reference_side=0):
    from dualflow.data import to_device
    from pocket_frame import pocket_frame
    pockets=to_device(source['pockets'],device)
    m=torch.as_tensor(matrix,dtype=torch.float64,device=device)
    assert torch.allclose(m[:3,:3].T@m[:3,:3],torch.eye(3,dtype=m.dtype,device=device),atol=1e-7)
    assert torch.linalg.det(m[:3,:3])>0 and torch.allclose(m[3],m.new_tensor([0,0,0,1]))
    xs=[p['coords'].double()+source['centers'][s].to(device).double() for s,p in enumerate(pockets)]
    xs[0]=transform(xs[0],m)
    centers=[(x*p['mask'][...,None]).sum(1,keepdim=True)/p['mask'].sum(1)[:,None,None] for x,p in zip(xs,pockets)]
    origin=(centers[0]+centers[1])*.5
    # One common rotation preserves the DualDiff relative alignment. Select
    # the reference endpoint by its stable preparation identity, not A/B order.
    _,basis=pocket_frame(xs[reference_side],pockets[reference_side]['mask'])
    out=[dict(p,coords=torch.where(p['mask'][...,None].bool(),(x-origin)@basis,0.).float()) for x,p in zip(xs,pockets)]
    return out,dict(A_to_B=m,origin_B=origin,basis_B=basis,reference_side=reference_side)

def restore(x,frame):
    xb=x.double()@frame['basis_B'].transpose(-1,-2)+frame['origin_B'];xa=transform(xb,torch.linalg.inv(frame['A_to_B']))
    assert torch.allclose(transform(xa,frame['A_to_B']),xb,atol=1e-7)
    return [xa.float(),xb.float()]
