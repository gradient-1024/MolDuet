"""Native SemlaLayer forward with a single parameter-free fusion boundary."""
import torch

def pair_mean(x):
    assert x.shape[0] % 2 == 0
    y=x.reshape(x.shape[0]//2,2,*x.shape[1:]).mean(1,keepdim=True)
    return y.expand(-1,2,*x.shape[1:]).flatten(0,1)

def mean_forward(
    self,
    equis,
    invs,
    edges,
    adj_matrix,
    node_mask,
    coords=None,
    cond_coords=None,
    cond_equis=None,
    cond_invs=None,
    cond_edges=None,
    cond_node_mask=None,
    cond_adj_matrix=None,
):
    """Compute output of Semla layer
    Args:
        equis (torch.Tensor): Equivariant features, shape [B, N, 3, d_equi]
        invs (torch.Tensor): Invariant features, shape [B, N, d_inv]
        edges (torch.Tensor): Edge features, shape [B, N, N, d_self_edge_in]
        adj_matrix (torch.Tensor): Adjacency matrix, shape [B, N, N], 1 is connected, 0 otherwise
        node_mask (torch.Tensor): Mask for nodes, shape [B, N], 1 for real, 0 otherwise
        cond_equis (torch.Tensor): Cond equivariant features, shape [B, N, 3, d_equi]
        cond_invs (torch.Tensor): Cond invariant features, shape [B, N, d_inv_cond]
        cond_edges (torch.Tensor): Edge features between self and cond, shape [B, N, N_c, d_cond_edge_in]
        cond_adj_matrix (torch.Tensor): Adj matrix to cond data, shape [B, N, N_c], 1 is connected, 0 otherwise

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Updated equivariant features, updated invariant features, self pairwise features, self-conditional
        pairwise features. Note that self pairwise features will be None if d_self_edge_out is None, and self
        -conditional pairwise features will be None if d_cond_edge_out is None.
        Tensor shapes: [B, N, 3, d_equi], [B, N, d_inv], [B, N, N, d_self_edge_out], [B, N, N_c, d_cond_edge_out]
    """

    if self.d_inv_cond is not None and cond_equis is None:
        raise ValueError(
            "The layer was initialised with conditional attention but cond_equis is missing."
        )

    if self.d_inv_cond is not None and cond_invs is None:
        raise ValueError(
            "The layer was initialised with conditional attention but cond_invs is missing."
        )

    if self.d_inv_cond is not None and cond_adj_matrix is None:
        raise ValueError(
            "The layer was initialised with conditional attention but cond_adj_matrix is missing."
        )

    # *** Self attention component ***
    invs_norm = self.self_attn_inv_norm(invs)
    equis_norm = (
        equis if self.fixed_equi else self.self_attn_equi_norm(equis, node_mask)
    )
    equi_updates, inv_updates, self_edge_feats = self.self_attention(
        equis_norm,
        invs_norm,
        edges,
        adj_matrix,
    )

    invs = invs + inv_updates
    if not self.fixed_equi:
        equis = equis + equi_updates

    # *** Conditional attention component ***
    cond_edge_feats = None
    if self.d_inv_cond is not None:
        equis, invs, cond_edge_feats = self._compute_cond_attention(
            equis,
            invs,
            cond_equis,
            cond_invs,
            cond_edges,
            node_mask,
            cond_adj_matrix,
        )

    # *** Feedforward component ***
    invs_norm = self.ff_inv_norm(invs)
    equis_norm = equis if self.fixed_equi else self.ff_equi_norm(equis, node_mask)

    inv_update = self.inv_ff(equis_norm.movedim(-1, 1), invs_norm)
    invs = invs + inv_update

    if not self.fixed_equi:
        equi_update = self.equi_ff(equis_norm, invs_norm)
        equis = equis + equi_update

    # Both copies are expressed in the same aligned frame. Merge before
    # coordinate projection and geometry-dependent edge recomputation.
    invs = pair_mean(invs)
    equis = pair_mean(equis)
    if self_edge_feats is not None:
        self_edge_feats = pair_mean(self_edge_feats)
    else:
        edges = pair_mean(edges)

    if self.intermediate_coord_updates and not self.fixed_equi:
        equis, coords, self_edge_feats = self._compute_intermediate_updates(
            equis,
            coords,
            edges=self_edge_feats if self_edge_feats is not None else edges,
            node_mask=node_mask,
            adj_matrix=adj_matrix,
        )
        if self.d_inv_cond is not None:
            cond_edge_feats = self._compute_intermediate_cond_updates(
                coords,
                cond_coords,
                cond_edges=cond_edge_feats,
                node_mask=node_mask,
                cond_node_mask=cond_node_mask,
                cond_adj_matrix=cond_adj_matrix,
            )
    else:
        if self_edge_feats is None:
            self_edge_feats = edges

    return equis, invs, coords, self_edge_feats, cond_edge_feats
