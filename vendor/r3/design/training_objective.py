"""Audited loss adapter; not an end-to-end dual-target trainer.

The caller supplies the *unmodified* upstream LossComputer class. Its methods
already apply task weights. This module never adds class weights, positive-edge
losses, focal losses, pseudo-conflict labels, or chemistry repair losses.
"""
from __future__ import annotations

import math
from typing import Any

import torch


LOSS_CONFIG = {
    "coord_loss_weight": 3.0,
    "type_loss_weight": 1.0,
    "charge_loss_weight": 2.0,
    "bond_loss_weight": 3.0,
    "bond_length_loss_weight": 5.0,
    "bond_angle_loss_weight": 10.0,
    "bond_angle_huber_delta": 0.5,
    "distance_loss_weight_lig_pocket": 10.0,
    "distance_loss_weight_lig": None,
    "distance_loss_weight_pocket": None,
    "smooth_distance_loss_weight_lig": None,
    "smooth_distance_loss_weight_pocket": None,
    "smooth_distance_loss_weight_lig_pocket": None,
    "dihedral_loss_weight": None,
    "lj_loss_weight": None,
    "energy_loss_weight": None,
    "affinity_loss_weight": None,
    "docking_loss_weight": None,
    "plddt_confidence_loss_weight": None,
    "use_velocity_loss": False,
    "use_t_loss_weights": False,
    "type_strategy": "ce",
    "bond_strategy": "ce",
    "predict_interactions": False,
    "flow_interactions": False,
    "mask_fixed_discrete_loss": False,
}
EXPECTED_TERMS = frozenset({
    "coord-loss", "type-loss", "charge-loss", "bond-loss",
    "bond-length-loss", "bond-angle-loss", "ligand_pocket_distance_loss",
})
CATEGORIES = ("atomics", "charges", "bonds")


def consensus_log_probabilities(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Log of the arithmetic probability mean, never softmax(probabilities).

    Float32 accumulation protects mixed-precision callers; float64 is retained
    for numerical verification. These log probabilities can be passed directly
    to upstream CE (which applies log_softmax), or exp() for joint sampling.
    """
    if first.shape != second.shape:
        raise ValueError("Both targets must predict the same chemical vocabulary and atoms")
    dtype = torch.float64 if first.dtype == second.dtype == torch.float64 else torch.float32
    lp1 = torch.log_softmax(first.to(dtype), dim=-1)
    lp2 = torch.log_softmax(second.to(dtype), dim=-1)
    return torch.logaddexp(lp1, lp2) - math.log(2.0)


def make_native_loss_computer(native_class: type) -> Any:
    return native_class(**LOSS_CONFIG)


class DualTargetObjective:
    """Two targets, one chemical target, mean geometric loss per paired sample.

    Native CE is evaluated twice with identical target/common probabilities and
    averaged, so its mathematical contribution is exactly one copy. Keeping
    native compute_losses intact avoids reimplementing any masks/normalizers.
    The two branches must have the same ligand padding, atom order and graph.
    De novo only; missing targets/inpainting require a separate reviewed route.
    """

    def __init__(self, native_class: type):
        self.native = make_native_loss_computer(native_class)

    def __call__(self, data, predicted, pocket_data, *, interpolated=None, prior=None, times=None):
        if not (len(data) == len(predicted) == len(pocket_data) == 2):
            raise ValueError("Exactly two complete target branches are required")
        for key in ("mask", *CATEGORIES):
            if data[0][key].shape != data[1][key].shape or not torch.equal(data[0][key], data[1][key]):
                raise ValueError(f"Paired ground-truth {key} differs; check atom mapping/microstate")
        mask = data[0]["mask"]
        if mask.ndim != 2 or not bool(mask.bool().any(-1).all()):
            raise ValueError("Every ligand must have at least one valid atom")
        if not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("Ligand masks must be binary")
        for k in range(2):
            if data[k]["coords"].shape != (*mask.shape, 3) or predicted[k]["coords"].shape != (*mask.shape, 3):
                raise ValueError("Ligand coordinates must exactly match [batch, atoms, 3]; broadcasting is forbidden")
            pm = pocket_data[k]["mask"]
            if pm.ndim != 2 or pm.shape[0] != mask.shape[0]:
                raise ValueError("Pocket mask must have the same batch dimension")
            if not bool(((pm == 0) | (pm == 1)).all()) or not bool(pm.bool().any(-1).all()):
                raise ValueError("Every pocket must have a binary, nonempty mask")
            if pocket_data[k]["coords"].shape != (*pm.shape, 3):
                raise ValueError("Pocket coordinates must exactly match [batch, pocket atoms, 3]")
            required = [data[k][key] for key in ("coords", "mask", *CATEGORIES)]
            required += [predicted[k][key] for key in ("coords", *CATEGORIES)]
            required += [pm, pocket_data[k]["coords"]]
            if any(value.device != mask.device for value in required):
                raise ValueError("Required ligand/pocket tensors must use one device")
        # Native multiplication by masks does not neutralize NaN padding.
        for group in (data, predicted, pocket_data):
            for branch in group:
                for key, value in branch.items():
                    if torch.is_tensor(value) and not bool(torch.isfinite(value).all()):
                        raise FloatingPointError(f"Non-finite input {key}, including padding")
        for key, vocabulary in (("atomics", 15), ("charges", 8), ("bonds", 5)):
            truth = data[0][key]
            active = mask.bool() if key != "bonds" else (mask.bool()[:, :, None] & mask.bool()[:, None, :])
            if truth.shape[-1] != vocabulary or predicted[0][key].shape != truth.shape:
                raise ValueError(f"Unexpected {key} tensor shape/vocabulary")
            valid_truth = truth[active]
            binary = ((valid_truth == 0) | (valid_truth == 1)).all()
            mass = valid_truth.sum(-1)
            # Native sparse adjacency leaves absent edges as all-zero vectors.
            # Native CE and geometry both use argmax, mapping these to class 0
            # (no bond), exactly like explicit one-hot class 0. Preserve this
            # representation; atoms/charges still require one-hot targets.
            allowed_mass = ((mass == 0) | (mass == 1)) if key == "bonds" else mass == 1
            if not bool(binary & allowed_mass.all()):
                raise ValueError(f"Invalid ground-truth {key} categorical encoding")
            if key != "bonds" and bool((valid_truth.argmax(-1) == 0).any()):
                raise ValueError(f"PAD is not a real {key} target")
        if not torch.equal(data[0]["bonds"], data[0]["bonds"].transpose(1, 2)):
            raise ValueError("Ground-truth bonds must be symmetric")
        bond_types = data[0]["bonds"].argmax(-1)
        if bool((bond_types.diagonal(dim1=1, dim2=2)[mask.bool()] != 0).any()):
            raise ValueError("Self bonds must have the native no-bond target")
        joint_logp = {key: consensus_log_probabilities(predicted[0][key], predicted[1][key])
                      for key in CATEGORIES}
        branch_terms = []
        for k in range(2):
            # Preserve each branch's own coordinates and fixed pocket frame.
            common_prediction = dict(predicted[k])
            common_prediction.update(joint_logp)
            terms = self.native.compute_losses(
                data[k], {} if interpolated is None else interpolated[k], common_prediction,
                prior=None if prior is None else prior[k], times=times,
                pocket_data=pocket_data[k], inpaint_mode=False, inpaint_mask=None,
            )
            if set(terms) != EXPECTED_TERMS:
                raise RuntimeError(f"Unexpected active native losses: {sorted(terms)}")
            if any(not bool(torch.isfinite(term).all()) for term in terms.values()):
                raise FloatingPointError("Non-finite native loss; do not skip the record or continue training")
            branch_terms.append(terms)
        terms = {name: (branch_terms[0][name] + branch_terms[1][name]) * 0.5
                 for name in sorted(EXPECTED_TERMS)}
        return {"total": sum(terms.values()), "terms": terms,
                "branch_terms": branch_terms, "joint_log_probabilities": joint_logp}
