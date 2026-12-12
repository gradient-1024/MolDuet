"""Generate from two external pocket tensors and a v2 EMA checkpoint."""
import argparse
import json
from pathlib import Path
import torch
from dualflow.model import load_native
from dualflow.data import to_device
from . import VERSION
from .behavior import behavior_record
from .config import validate_config
from .model import MolDuet
from .sampling import sample_request
from .training import cpu_tree


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'official', 'pockets', 'output'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--atoms', type=int, required=True)
    p.add_argument('--samples', type=int, default=20)
    p.add_argument('--seed', type=int, default=202609260)
    p.add_argument('--condition-id', default='external_pair')
    p.add_argument('--engineering', action='store_true')
    args = p.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    expected = 'engineering_validation_only' if args.engineering else 'molduet_training'
    if saved.get('format') != VERSION or saved.get('purpose') != expected or saved.get('behavior') != behavior_record():
        raise ValueError('Checkpoint version/purpose does not match generation')
    if not args.engineering and not (saved['stage'] == 1 and saved['complete']):
        raise ValueError('Production generation requires the complete final tail EMA')
    config = validate_config(saved['config'])
    if args.atoms < 1 or args.samples < 1:
        raise ValueError('Atom and sample counts must be positive')
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native, *_ = load_native(args.official)
    native.builder.n_workers = 1
    model = MolDuet(native, **config['architecture']).to(device)
    model.load_state_dict(saved['ema'], strict=True)
    pockets = to_device(torch.load(args.pockets, map_location='cpu', weights_only=False), device)
    if len(pockets) != 2 or any(p['coords'].shape[0] != 1 for p in pockets):
        raise ValueError('Provide two native pocket tensor dictionaries, batch size one')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    for i in range(args.samples):
        result = sample_request(model, pockets, [args.atoms], args.condition_id, i,
                                seed=args.seed, engineering=args.engineering)
        torch.save(cpu_tree(result), output / f'sample_{i:04d}.pt')
    (output / 'receipt.json').write_text(json.dumps(dict(version=VERSION, samples=args.samples,
        checkpoint=str(Path(args.checkpoint).resolve()), ema=True, engineering=args.engineering), indent=2))


if __name__ == '__main__':
    main()
