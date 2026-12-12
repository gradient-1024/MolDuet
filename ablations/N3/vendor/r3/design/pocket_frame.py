"""A fixed proper frame per pocket; no target-to-target vector mixing.

The published generator has measurable orientation dependence. Canonicalizing
all geometric inputs makes its wrapper independent of the input global frame
on non-degenerate pockets. Selection is geometric and explicitly rejects
ambiguous anchors instead of choosing a global-axis-dependent fallback.
"""
import torch


def pocket_frame(coords, mask, relative_gap=1e-7):
    x=coords.double()
    valid=mask.bool()
    count=valid.sum(-1,keepdim=True)
    if (count<3).any():raise ValueError('pocket has fewer than three atoms')
    center=(x*valid.unsqueeze(-1)).sum(1,keepdim=True)/count.unsqueeze(-1)
    y=x-center
    radius=y.square().sum(-1).masked_fill(~valid,float('-inf'))
    r2,idx=radius.topk(2,dim=-1)
    if ((r2[:,0]-r2[:,1])<=relative_gap*r2[:,0].clamp_min(1)).any():
        raise ValueError('ambiguous first pocket anchor')
    batch=torch.arange(len(x),device=x.device)
    e1=y[batch,idx[:,0]]
    e1=e1/e1.norm(dim=-1,keepdim=True)
    perp=y-(y*e1[:,None]).sum(-1,keepdim=True)*e1[:,None]
    dist=perp.square().sum(-1).masked_fill(~valid,float('-inf'))
    d2,jdx=dist.topk(2,dim=-1)
    if (d2[:,0]<1e-10).any() or ((d2[:,0]-d2[:,1])<=relative_gap*d2[:,0].clamp_min(1)).any():
        raise ValueError('degenerate or ambiguous second pocket anchor')
    e2=perp[batch,jdx[:,0]]
    e2=e2/e2.norm(dim=-1,keepdim=True)
    e3=torch.linalg.cross(e1,e2,dim=-1)
    basis=torch.stack((e1,e2,e3),dim=-1)
    assert (torch.linalg.det(basis)>0.999999).all()
    return center,basis


def into_frame(coords,frame,mask=None):
    center,basis=frame
    result=((coords.double()-center)@basis).to(coords.dtype)
    return result if mask is None else result*mask.unsqueeze(-1)


def from_frame(coords,frame,mask=None):
    center,basis=frame
    result=(coords.double()@basis.transpose(-1,-2)+center).to(coords.dtype)
    return result if mask is None else result*mask.unsqueeze(-1)


def canonical_forward(model,ligand,pocket,times,cond_batch=None,frame=None,**kwargs):
    frame=pocket_frame(pocket['coords'],pocket['mask']) if frame is None else frame
    lig={**ligand,'coords':into_frame(ligand['coords'],frame,ligand['mask'])}
    poc={**pocket,'coords':into_frame(pocket['coords'],frame,pocket['mask'])}
    cond=None if cond_batch is None else {**cond_batch,'coords':into_frame(cond_batch['coords'],frame,ligand['mask'])}
    # Geometry may arrive in float64 for an accurate rigid transform; the
    # pretrained network retains the dtype of its categorical input features.
    network_dtype=ligand['atomics'].dtype
    lig['coords']=lig['coords'].to(network_dtype)
    poc['coords']=poc['coords'].to(network_dtype)
    if cond is not None:cond['coords']=cond['coords'].to(network_dtype)
    # This forward-level reference wrapper recomputes the pocket encoding.
    # A cache supplied by the native sampler was built in its original frame.
    # Production integration should canonicalize once before making the cache.
    kwargs.pop('pocket_equis',None)
    kwargs.pop('pocket_invs',None)
    out=model(lig,poc,times,cond_batch=cond,**kwargs)
    return {**out,'coords':from_frame(out['coords'],frame,ligand['mask'])}
