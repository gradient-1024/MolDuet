"""Run portable, immutable sampling requests with a final EMA checkpoint."""
import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import time

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    partial.replace(path)


def load_requests(path, input_root):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Requests must be a nonempty JSON array')
    identifiers = set(); streams = set(); paths = {}; root = Path(input_root).resolve()
    for row in rows:
        ident = row['request_id']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', ident) or ident in identifiers:
            raise ValueError('Unsafe or duplicate request_id')
        identifiers.add(ident)
        if (not isinstance(row['condition_id'], str) or not row['condition_id']
                or type(row['replicate']) is not int or row['replicate'] < 0
                or type(row['atom_count']) is not int or row['atom_count'] < 1):
            raise ValueError('Invalid condition, replicate or atom_count')
        stream = (row['condition_id'], row['replicate'])
        if stream in streams:
            raise ValueError('Duplicate condition/replicate RNG stream')
        streams.add(stream)
        raw = row['input_path']; relative = PurePosixPath(raw)
        if relative.is_absolute() or '..' in relative.parts or '\\' in raw or ':' in raw:
            raise ValueError('input_path must be relative to --input-root')
        source = (root / relative).resolve()
        if not source.is_relative_to(root) or not source.is_file():
            raise ValueError('Missing input or input outside --input-root: ' + raw)
        digest = row['input_sha256']
        if not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError('Invalid input_sha256')
        if source not in paths:
            paths[source] = fingerprint(source)
        if paths[source] != digest:
            raise ValueError('Input SHA256 mismatch: ' + raw)
    return rows


def check_source(source, row):
    import torch
    if int(source['atom_count']) != row['atom_count']:
        raise ValueError('Request atom count differs from input')
    if len(source['pockets']) != 2 or len(source['centers']) != 2:
        raise ValueError('Exactly two pockets and centers are required')
    for center in source['centers']:
        if not torch.is_tensor(center) or center.shape[-1] != 3 or not torch.isfinite(center).all():
            raise ValueError('Input center must contain finite Cartesian coordinates')


def export_raw(model, raw, dest):
    import numpy as np
    graph, mask = raw['graph'], raw['mask']
    n = int(mask[0].sum()); decoded = []; errors = []
    if len(raw['coordinates']) != 2:
        raise ValueError('Raw output must contain two coordinate branches')
    np.savez_compressed(dest/'heads.npz', **{
        k: (v[0, :n, :n] if k == 'bonds' else v[0, :n]).detach().cpu().numpy()
        for k, v in raw['decoding_probabilities'].items()})
    for side, xyz in enumerate(raw['coordinates']):
        error = None
        try:
            mol = model.native.builder.mols_from_tensors(
                xyz, graph['atomics'], mask, bond_dists=graph['bonds'],
                charge_dists=graph['charges'], sanitise=False, valence_repair=False)[0]
        except Exception as exception:
            mol = None; error = type(exception).__name__ + ': ' + str(exception)
        path = dest/f'branch_{side}.bin'
        if mol is not None:
            binary = mol.ToBinary()
            if path.exists() and path.read_bytes() != binary:
                raise RuntimeError('Recovered molecular decoding differs from saved result')
            path.write_bytes(binary)
        elif path.exists():
            raise RuntimeError('Saved branch exists but raw decoding failed')
        decoded.append(mol is not None); errors.append(error)
    write_json(dest/'RESULT.json', dict(request_id=raw['request_id'], raw_saved=True,
        decoded=decoded, decode_errors=errors, atoms=n,
        generation_seconds=raw['generation_seconds']))


def run(args, package='molduet', purpose='molduet_training'):
    import torch
    from training_objective import LOSS_CONFIG
    from molduet.inference_state import require_final_ema
    from molduet.training import cpu_tree
    from dualflow.data import to_device
    from dualflow.model import load_native
    module = importlib.import_module(package)
    validate_config = importlib.import_module(package+'.config').validate_config
    behavior_record = importlib.import_module(package+'.behavior').behavior_record
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = validate_config(saved['config'])
    if args.config and json.loads(args.config.read_text(encoding='utf-8')) != config:
        raise ValueError('--config does not match checkpoint configuration')
    require_final_ema(saved, config, version=module.VERSION, behavior=behavior_record(),
                      loss_config=LOSS_CONFIG, purpose=purpose)
    rows = load_requests(args.requests, args.input_root)
    if args.workers < 1 or not 0 <= args.rank < args.workers:
        raise ValueError('Require workers >= 1 and 0 <= rank < workers')
    checked = {}
    for row in rows:
        source_path = args.input_root / row['input_path']
        if source_path not in checked:
            source = torch.load(source_path, map_location='cpu', weights_only=False)
            check_source(source, row); checked[source_path] = row['atom_count']
        if checked[source_path] != row['atom_count']:
            raise ValueError('Conflicting atom counts for one input')
    provenance = dict(config=config, behavior=behavior_record(), seed=config['common_eval_seed'],
        checkpoint_sha256=fingerprint(args.checkpoint),
        backbone_init_sha256=fingerprint(args.backbone_init),
        requests_sha256=fingerprint(args.requests), attempts=len(rows), automatic_resampling=False)
    if args.validate_only:
        print(f'Validated final EMA and {len(rows)} requests ({len(checked)} inputs).')
        return
    device = torch.device('cuda:'+args.device if args.device.isdigit() else args.device)
    if device.type == 'cuda':torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native, *_ = load_native(args.backbone_init); native.builder.n_workers = 1
    cls = importlib.import_module(package+'.model').MolDuet
    sample_request = importlib.import_module(package+'.sampling').sample_request
    model = cls(native, **config['architecture']).to(device).eval().requires_grad_(False)
    model.load_state_dict(saved['ema'], strict=True); del saved
    root = args.output; root.mkdir(parents=True, exist_ok=True)
    with (root/'MANIFEST.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root/'RUN.json').exists():
            if json.loads((root/'RUN.json').read_text()) != provenance:
                raise ValueError('Output directory belongs to different requests or model state')
        else:write_json(root/'RUN.json', provenance)
    with (root/f'RANK_{args.rank}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for i, row in enumerate(rows):
            if i % args.workers != args.rank:continue
            dest = root/row['request_id']
            if dest.exists():
                if not (dest/'REQUEST.json').is_file() or json.loads((dest/'REQUEST.json').read_text()) != row:
                    raise ValueError('Saved request differs')
                if (dest/'RESULT.json').exists():
                    result = json.loads((dest/'RESULT.json').read_text())
                    if result['request_id'] != row['request_id'] or not result['raw_saved']:
                        raise ValueError('Incomplete result record')
                    for name in ['raw.pt', 'heads.npz'] + [f'branch_{s}.bin' for s, ok in enumerate(result['decoded']) if ok]:
                        if not (dest/name).is_file():raise ValueError('Missing saved output: '+name)
                    continue
                if (dest/'raw.pt').is_file():
                    raw = torch.load(dest/'raw.pt', map_location=device, weights_only=False)
                    if raw['request_id'] != row['request_id']:raise ValueError('Raw request differs')
                    export_raw(model, raw, dest); continue
                raise RuntimeError('Request has no committed raw output; automatic resampling is disabled')
            if (root/'STOP').exists() or time.time() >= float(os.environ.get('MOLDUET_STOP_DISPATCH_AT', 'inf')):
                return
            source_path = args.input_root/row['input_path']
            if fingerprint(source_path) != row['input_sha256']:raise ValueError('Input changed during sampling')
            source = torch.load(source_path, map_location='cpu', weights_only=False)
            check_source(source, row)
            dest.mkdir(); write_json(dest/'REQUEST.json', row)
            pockets = to_device(source['pockets'], device); tick = time.perf_counter()
            raw = sample_request(model, pockets, [row['atom_count']], row['condition_id'],
                                 row['replicate'], seed=config['common_eval_seed'])
            raw['coordinates'] = [xyz+source['centers'][s].to(device) for s, xyz in enumerate(raw['coordinates'])]
            raw.update(request_id=row['request_id'], coordinate_frame='original_global_after_input_center_restore',
                       input_centers=source['centers'], generation_seconds=time.perf_counter()-tick)
            torch.save(cpu_tree(raw), dest/'raw.partial'); (dest/'raw.partial').replace(dest/'raw.pt')
            export_raw(model, raw, dest)
            print(row['request_id'], 'saved', flush=True)


def main(package='molduet', purpose='molduet_training'):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--requests', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path)
    p.add_argument('--checkpoint', type=Path, default=Path('checkpoints/MolDuet_ema.pt'))
    p.add_argument('--backbone-init', '--official', dest='backbone_init', type=Path,
                   default=Path('checkpoints/MolDuet_backbone_init.ckpt'))
    p.add_argument('--input-root', type=Path, default=ROOT)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--validate-only', action='store_true')
    args = p.parse_args()
    if package != 'molduet' and args.checkpoint == Path('checkpoints/MolDuet_ema.pt'):
        p.error('Supply the selected ablation final EMA with --checkpoint')
    run(args, package, purpose)


if __name__ == '__main__':main()
