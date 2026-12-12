"""The shared dual-Dock score domain for benchmark statistics."""
import json
import math
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def score_upper_bound():
    policy=Path(__file__).resolve().parents[1]/'data/BENCHMARK_POLICY.json'
    return float(json.loads(policy.read_text())['dock_acceptance']['maxvina_upper_bound_kcal_mol'])


def accepted_dual_score(scores, upper_bound=None):
    upper_bound=score_upper_bound() if upper_bound is None else upper_bound
    return (len(scores)==2 and all(type(x) in (int,float) and math.isfinite(x) for x in scores)
            and max(scores)<=upper_bound)
