"""Portable scientific-input loading shared by the released analysis commands."""
from pathlib import Path
import json
import math
try:
    from .benchmark_policy import validate_attempt_grid
except ImportError:
    from benchmark_policy import validate_attempt_grid

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing scientific input {path}. Extract current_metrics.zip with scripts/fetch_assets.py --asset current_metrics.zip --extract, or supply an explicit input root.')
    return json.loads(path.read_text(encoding='utf-8-sig'))

def load_attempts(root=ROOT):
    root=Path(root)
    try:
        from .dock_acceptance import accepted_dual_score
    except ImportError:
        from dock_acceptance import accepted_dual_score
    rows=read(root/'results/current/affinity/attempts.json')
    policy=validate_attempt_grid(rows,require_all_groups=True)
    n=policy['total_evaluation_slots']
    if len(rows)!=n or len({r['id'] for r in rows})!=n:
        raise ValueError('Expected one unique ID per scheduled evaluation slot')
    for r in rows:
        if not r['reference_complete'] or not all(math.isfinite(x) for x in r['reference_scores']):
            raise ValueError('Every target-specific reference must have a finite score')
        if r['dual_Dock']:
            assert r['chemical_valid'] and all(math.isfinite(x) for x in r['scores'])
            assert r['MaxVina']==max(r['scores']) and accepted_dual_score(r['scores'])
        assert r['DHA']==bool(r['dual_Dock'] and all(s<t for s,t in zip(r['scores'],r['reference_scores'])))
    return rows

def compare(actual, expected, path='root'):
    if isinstance(actual,dict):
        if actual.keys()!=expected.keys():raise ValueError(f'Different fields: {path}')
        for k,v in actual.items():compare(v,expected[k],path+'/'+k)
    elif isinstance(actual,list):
        if len(actual)!=len(expected):raise ValueError(f'Different row counts: {path}')
        for i,(a,b) in enumerate(zip(actual,expected)):compare(a,b,path+'/'+str(i))
    elif isinstance(actual,float) and isinstance(expected,(int,float)):
        if not math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-10):raise ValueError(f'Different value: {path}')
    elif actual!=expected:raise ValueError(f'Different value: {path}')

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
