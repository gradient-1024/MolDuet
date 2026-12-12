"""Check published alignment geometry and score consistency without docking.

This checks the archived selected transform, not reselection from unarchived
anchor candidates. It performs no generation or coordinate optimization.
"""
import argparse
import json
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'release_assets.json').is_file())


def validate(record):
    import numpy as np
    assert record['criterion']=='minimum max(rawDockA,rawDockB), stable index tie break'
    assert record['canonical_reference_side'] in (0,1)
    if not record['success']:return False
    matrix=np.asarray(record['transform_A_to_B'],dtype=float)
    assert matrix.shape==(4,4) and np.isfinite(matrix).all()
    assert np.allclose(matrix[3],[0,0,0,1],atol=1e-8)
    rotation=matrix[:3,:3]
    assert np.allclose(rotation.T@rotation,np.eye(3),atol=1e-7)
    assert np.isclose(np.linalg.det(rotation),1,atol=1e-7)
    assert 0<=record['index']<record['probes_attempted']
    assert record['probes_qualified']>0
    assert all(s['success'] for s in record['sides'])
    assert np.isclose(max(s['vina_dock_raw'] for s in record['sides']),record['MaxVina'])
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,default=ROOT/'data/PAIR_RECEPTOR_INDEX.json')
    args=p.parse_args();rows=json.loads(args.index.read_text(encoding="utf-8"));success=0
    for row in rows:
        path=ROOT/row['alignment'];success+=validate(json.loads(path.read_text(encoding="utf-8")))
    print(json.dumps(dict(pairs=len(rows),successful_alignments=success,geometry_and_scores_consistent=True)))


if __name__=='__main__':main()
