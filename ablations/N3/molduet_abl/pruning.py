"""Exact algebraic B7 dead-path removal AFTER original initialization.

Deletion follows the static graph, never a measured zero gradient. Shared aliases
are rejected. Linear biases and every surviving residual/read/gate are preserved.
No random operation occurs in this module. Floating-point GEMM shape changes mean
numerical equivalence is tested with tolerances, not promised bitwise trajectories.
"""
import torch
from torch import nn
from torch.nn import functional as F

class ContractedLinear(nn.Module):
    def __init__(self, original, keep):
        super().__init__()
        self.in_features=len(keep);self.out_features=original.out_features
        self.weight=nn.Parameter(original.weight.detach()[:,keep].clone(),requires_grad=original.weight.requires_grad)
        self.bias=original.bias
    def forward(self,x):return F.linear(x,self.weight,self.bias)

def prune_b7(model):
    if model.variant!='B7':return None
    aliases={}
    for name,p in model.named_parameters(remove_duplicate=False):aliases.setdefault(id(p),[]).append(name)
    removed=[];slices={};removed_buffers=[]
    def whole(parent,attribute,path,reason):
        module=getattr(parent,attribute)
        for name,p in module.named_parameters():
            full=path+'.'+name
            if aliases[id(p)]!=[full]:raise ValueError(('Shared parameter cannot be pruned',full,aliases[id(p)]))
            removed.append(dict(name=full,shape=list(p.shape),numel=p.numel(),mode='whole_parameter',reason=reason,shared_aliases=aliases[id(p)],bias_removed=full.endswith('.bias')))
        delattr(parent,attribute)
    def columns(net,path,keep,reason):
        linear=net[0];name=path+'.0.weight'
        if aliases[id(linear.weight)]!=[name]:raise ValueError(('Shared linear cannot be contracted',name))
        dropped=sorted(set(range(linear.in_features))-set(keep))
        slices[name]=keep
        removed.append(dict(name=name,old_shape=list(linear.weight.shape),new_shape=[linear.out_features,len(keep)],removed_columns=dropped,numel=linear.out_features*len(dropped),mode='input_columns',reason=reason,shared_aliases=aliases[id(linear.weight)],bias_removed=False,bias_retained=path+'.0.bias'))
        net[0]=ContractedLinear(linear,keep)
    blocks=[(f'exchanges.{i}',b) for i,b in enumerate(model.exchanges)]+[('final_write',model.final_write)]
    for prefix,b in blocks:
        nd=b.shared_node_norm.normalized_shape[0];ed=b.shared_edge_norm.normalized_shape[0]
        for attr in ['node_write','edge_write']:
            whole(b,attr,prefix+'.'+attr,'All consumers flow exclusively through zeros_like(pool); neither value nor gradient reaches objective or output.')
        if not b.feedback:
            for attr in ['node_norm','edge_norm']:whole(b,attr,prefix+'.'+attr,'Final-write normalization only feeds deleted write paths; feedback is absent.')
        delattr(b,'centers');removed_buffers.append(prefix+'.centers')
        columns(b.shared_node_update,prefix+'.shared_node_update',list(range(nd)),'Two pooled node halves are identically zero; keep shared-state columns and bias.')
        width=b.shared_edge_update[0].in_features
        columns(b.shared_edge_update,prefix+'.shared_edge_update',list(range(ed))+list(range(3*ed,width)),'Two pooled edge halves are identically zero; keep shared edge, updated-node sum/difference and bias.')
    head=model.chemical_head
    columns(head.node_fusion,'chemical_head.node_fusion',list(range(model.graph_init.nodes[-1].out_features)),'Pooled private-node halves zero; keep shared-node input, biases and original local mean residual.')
    columns(head.edge_fusion,'chemical_head.edge_fusion',list(range(model.graph_init.edges[-1].out_features)),'Pooled private-edge halves zero; keep shared-edge input, biases and original local mean residual.')
    report=dict(rule='static_zero_pool_disconnect_only',removed=removed,removed_numel=sum(x['numel'] for x in removed),slices=slices,removed_buffers=removed_buffers,initialization='full legacy construction then deterministic projection',random_draws_added=0,bias_residual_gate_policy='Delete biases only inside fully dead modules; retain every bias in surviving updates/fusions, all three conditioned read/gate branches, both chemical local-mean residuals.',sharing='Every deletion checks complete named-parameter alias set.')
    model._pruning_manifest=report
    return report

def project_legacy_state_for_equivalence(model,state,*,engineering=False):
    if not engineering:raise ValueError('Legacy state projection is restricted to engineering equivalence tests')
    manifest=model._pruning_manifest;expected=model.state_dict()
    removed={x['name'] for x in manifest['removed'] if x['mode']=='whole_parameter'}|set(manifest['removed_buffers'])
    if set(state)-set(expected)!=removed or set(expected)-set(state):raise ValueError('Legacy state schema mismatch')
    projected={k:(state[k][:,manifest['slices'][k]].clone() if k in manifest['slices'] else state[k].clone()) for k in expected}
    if any(projected[k].shape!=v.shape for k,v in expected.items()):raise ValueError('Projected state shape mismatch')
    return projected
