"""Decode saved outputs; no model checkpoint or GPU is required."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from molduet.naming import model_key
from evaluation.raw_outputs import (assess_molecule, decode_attempt, decode_dualdiff_v3,
    read_record, repository_path, require_environment, require_dualdiff_v3_environment,
    _reconstruction, DUALDIFF_V3_POLICY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=model_key, metavar='METHOD', choices=['MolDuet', 'Full', 'N1', 'N2', 'N3', 'N4', 'LateFusion', 'SimpleFusion', 'DualDiff', 'FuseDiff'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--attempt', help='Optional exact attempt ID; otherwise all attempts are decoded')
    parser.add_argument('--output', type=Path, help='Optional output folder for chemically valid native .bin structures')
    parser.add_argument('--decoder-version', choices=['current', 'legacy', 'dualdiff-v3'], default='current',
                        help='Current selects DualDiff V3 and unchanged official decoders for other methods; legacy is only for reproducing the previous native archive')
    args = parser.parse_args()
    model = {'MolDuet': 'Full', 'N4': 'LateFusion'}.get(args.model, args.model)
    if args.decoder_version == 'current':
        args.decoder_version = 'dualdiff-v3' if model == 'DualDiff' else 'legacy'
    if args.decoder_version=='dualdiff-v3':
        if model!='DualDiff':
            parser.error('dualdiff-v3 applies only to DualDiff')
        require_dualdiff_v3_environment()
    else:
        require_environment(model)
    from rdkit import Chem
    # Restrict catchable scientific reconstruction failures. Runtime, memory,
    # installation, I/O and programmer errors must not become failed samples.
    reconstruction_errors=(ValueError,Chem.rdchem.MolSanitizeException)
    if model in {'DualDiff','FuseDiff'}:
        reconstruction_errors+=(_reconstruction(model.lower()).MolReconsError,)
    path = repository_path(args.root, f'results/raw_outputs/{model}/index.json')
    index = json.loads(path.read_text(encoding='utf-8'))
    rows = [row for row in index['attempts'] if not args.attempt or row['id'] == args.attempt]
    if not rows:
        raise ValueError('Attempt not found')
    counts = Counter()
    cached_path, raw = None, None
    for row in rows:
        if row['tensors'] != cached_path:
            raw = read_record(repository_path(args.root, row['tensors']), repository_path(args.root, row['metadata']))
            cached_path = row['tensors']
        counts['attempts'] += 1
        try:
            if args.decoder_version=='dualdiff-v3':
                mols, meta=decode_dualdiff_v3(raw,batch_index=row.get('batch_index'),
                    transform_A_to_B=row.get('transform_A_to_B'))
                counts['official_N4_charge_repairs']+=int(meta['official_N4_charge_repair'])
            else:
                mols = decode_attempt(raw, model, batch_index=row.get('batch_index'),
                                      transform_A_to_B=row.get('transform_A_to_B'))
            outcomes = [assess_molecule(mol) for mol in mols]
            counts['stereo_diagnostic_errors']+=sum(x.get('stereo_diagnostics',{}).get('status')=='error' for x in outcomes)
            valid = all(item['valid'] for item in outcomes)
            if not valid:
                counts['chemical_invalid'] += 1
        except reconstruction_errors as exc:
            counts['reconstruction_failure'] += 1
            valid = False
            if args.attempt:
                print(json.dumps({'id': row['id'], 'error': type(exc).__name__}))
        if valid != row['native_valid']:
            if args.decoder_version=='legacy':
                raise RuntimeError('Reconstruction differs from the archived outcome: ' + row['id'])
            counts['outcome_changed_from_legacy']+=1
        if valid:
            counts['valid_attempts'] += 1
            counts['valid_conformers'] += len(mols)
            if args.output:
                folder = args.output / row['id']
                folder.mkdir(parents=True, exist_ok=True)
                for side, mol in enumerate(mols):
                    target = folder / f'side_{side}.bin'
                    flags=Chem.PropertyPickleOptions.AllProps|Chem.PropertyPickleOptions.CoordsAsDouble
                    data = mol.ToBinary(flags) if args.decoder_version=='dualdiff-v3' else mol.ToBinary()
                    if target.exists() and target.read_bytes() != data:
                        raise RuntimeError('Existing output differs: ' + str(target))
                    target.write_bytes(data)
    print(json.dumps(dict(model=model,decoder_policy=DUALDIFF_V3_POLICY if args.decoder_version=='dualdiff-v3' else 'legacy_native_archive', **counts), indent=2))


if __name__ == '__main__':
    main()
