"""Create portable DP-M/DP-E requests with the benchmark condition IDs and sizes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from molduet.naming import MODEL_NAMES, panel_key, model_key

ROOT = Path(__file__).resolve().parents[1]


def build(root, dataset, model='Full', samples_per_pair=None, pair=None):
    root = Path(root).resolve()
    dataset, model = panel_key(dataset), model_key(model)
    if dataset == 'A100':
        source = json.loads((root/'data/A100/pairs.json').read_text(encoding='utf-8'))
        pairs = [dict(pair=p['pair_index'], atom_count=p['atom_count'], input_path=p['input_pt'],
                      condition_id='__'.join(p['endpoints'])+'__N'+str(p['atom_count'])) for p in source]
        default_budget = 20
    elif dataset == 'R10':
        source = json.loads((root/'data/R10/MANIFEST.json').read_text(encoding='utf-8'))['pairs']
        pairs = [dict(pair=p['pair_index'], atom_count=p['generation_atom_count'], input_path=p['input']['path'],
                      condition_id='R10_'+p['pair_id']) for p in source]
        default_budget = 32
    else:
        raise ValueError('Choose DP-M or DP-E')
    if pair is not None:
        pairs = [p for p in pairs if p['pair'] == pair]
        if not pairs:raise ValueError('Unknown pair index')
    count = default_budget if samples_per_pair is None else samples_per_pair
    if type(count) is not int or count < 1:raise ValueError('samples_per_pair must be positive')
    rows = []
    for item in pairs:
        path = (root/item['input_path']).resolve()
        if not path.is_relative_to(root):raise ValueError('Input is outside root')
        with path.open('rb') as f:digest = hashlib.file_digest(f, 'sha256').hexdigest()
        for rep in range(count):
            rows.append(dict(item, request_id=f"{model}__{dataset}_p{item['pair']:03d}_r{rep:03d}",
                             replicate=rep, input_sha256=digest))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--dataset',type=panel_key, choices=['A100','R10'], metavar='{DP-M,DP-E}',required=True)
    p.add_argument('--model',type=model_key, choices=['Full','N1','N3','LateFusion'], metavar='{MolDuet,Write-only,No-pooling,End-fusion}',default='Full')
    p.add_argument('--samples-per-pair',type=int)
    p.add_argument('--pair',type=int,help='Optional zero-based pair index')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows=build(a.root,a.dataset,a.model,a.samples_per_pair,a.pair)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(rows,indent=2)+'\n')
    print(f'Wrote {len(rows)} requests: {a.output}')


if __name__=='__main__':main()
