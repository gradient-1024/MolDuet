"""Full-rank paired coordinate prior; native Gaussian marginals are retained."""
import math
import torch

PAIR_CORRELATION = .95

def correlate(first, second, rho=0.95):
    if not 0 <= rho < 1:
        raise ValueError('Require 0 <= rho < 1 for a nonsingular joint prior')
    if first.shape != second.shape:
        raise ValueError('Paired coordinate noise shapes differ')
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise FloatingPointError('Nonfinite coordinate prior')
    if rho == 0:
        return (first, second)
    a = (math.sqrt(1 + rho) + math.sqrt(1 - rho)) * 0.5
    b = (math.sqrt(1 + rho) - math.sqrt(1 - rho)) * 0.5
    return (a * first + b * second, b * first + a * second)
