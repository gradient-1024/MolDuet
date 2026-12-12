"""Recalculate conditional MMFF94s local relaxation energy per heavy atom."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
from contextlib import ExitStack
import zipfile
from concurrent.futures import ProcessPoolExecutor
from current_inputs import ROOT,read,save
from native_metrics import strain_endpoints


def plan_recalculation(inputs, structures, missing_structures='error'):
    """Resolve every source before relaxation; retained results must be excluded."""
    if missing_structures not in ('error', 'preserve-excluded'):
        raise ValueError('Unknown missing-structure policy')
    structures = Path(structures)
    if not structures.exists():
        raise FileNotFoundError(f'Native structure source does not exist: {structures}')
    keys = set()
    for row in inputs:
        identifier, side = row['id'], row['side']
        if (not isinstance(identifier, str) or not identifier
                or any(c in identifier for c in '/\\:') or identifier in ('.', '..')
                or type(side) is not int or side not in (0, 1)):
            raise ValueError('Expected a native attempt ID and side 0 or 1')
        key = (identifier, side)
        if key in keys:
            raise ValueError(f'Duplicate native side: {identifier}/side_{side}')
        keys.add(key)
        model, separator, suffix = identifier.partition('__')
        if not separator or (model, suffix.split('_')[0]) != (row['model'], row['dataset']):
            raise ValueError(f'Native side metadata does not match its ID: {identifier}')

    with ExitStack() as stack:
        archive = None
        if not structures.is_dir():
            archive = stack.enter_context(zipfile.ZipFile(structures))
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError('Native structure ZIP contains duplicate members')
            names = set(names)
        present, absent = [], []
        for row in inputs:
            relative = f"{row['id']}/side_{row['side']}.bin"
            member = 'native/' + relative
            exists = member in names if archive else (structures/relative).is_file()
            (present if exists else absent).append(row)
        if absent:
            examples = ', '.join(f"{r['id']}/side_{r['side']}" for r in absent[:4])
            if missing_structures == 'error':
                raise FileNotFoundError(f'{len(absent)} original native conformers are absent: {examples}. '
                    'To retain recorded results outside endpoint admission, use --missing-structures preserve-excluded.')
            retained, _ = strain_endpoints(absent)
            admitted = [r for r in retained if r['conditional_energy_proxy_admitted']]
            if admitted:
                names_admitted = ', '.join(f"{r['id']}/side_{r['side']}" for r in admitted[:4])
                raise ValueError(f'Cannot retain recorded results for {len(admitted)} admitted conformers '
                                 f'without original coordinates: {names_admitted}')
        else:
            retained = []
        tasks = []
        for row in present:
            relative = f"{row['id']}/side_{row['side']}.bin"
            raw = archive.read('native/' + relative) if archive else (structures/relative).read_bytes()
            tasks.append((row['id'], row['side'], raw))
    retained_keys = {(r['id'], r['side']) for r in retained}
    sources = dict(protocol='mmff94s_relaxation_sources_v1',
        missing_structure_policy=missing_structures,
        counts=dict(original_coordinates=len(tasks), recorded_excluded_result=len(retained)),
        records=[dict(id=r['id'], side=r['side'],
                      source_kind=('recorded_excluded_result' if (r['id'], r['side']) in retained_keys
                                   else 'original_coordinates')) for r in inputs])
    return tasks, retained, sources


def recalculate(inputs, structures, workers, missing_structures='error'):
    from native_strain import calculate
    tasks, retained, sources = plan_recalculation(inputs, structures, missing_structures)
    print(f'Relaxation inputs: {len(tasks)} original conformers; '
          f'{len(retained)} recorded excluded results.', flush=True)
    values = {(r['id'], r['side']): r for r in retained}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(calculate, tasks, chunksize=20):
            values[row['id'], row['side']] = row
    return [values[r['id'], r['side']] for r in inputs], sources


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strain-rows',type=Path,default=ROOT/'results/current/native/STRAIN_ROWS.json',help='Original fixed-parameter relaxation records with source/final identity evidence')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--structures',type=Path,help='Explicitly recalculate fixed-MMFF94s energies from this original native ZIP or native/ directory, using --strain-rows as the side selection')
    p.add_argument('--missing-structures',choices=['error','preserve-excluded'],default='error',
                   help='Require every original conformer, or retain recorded results only for sides excluded by the endpoint rule')
    p.add_argument('--workers',type=int,default=16,help='CPU processes for explicit --structures energy recalculation')
    a=p.parse_args()
    if a.output.exists():p.error('--output must be new')
    if a.workers < 1:p.error('--workers must be positive')
    if not a.structures and a.missing_structures!='error':p.error('--missing-structures requires --structures')
    inputs=read(a.strain_rows);sources=None
    if a.structures:
        inputs,sources=recalculate(inputs,a.structures,a.workers,a.missing_structures)
    rows,summary=strain_endpoints(inputs)
    save(a.output/'STRAIN_ROWS.json',rows);save(a.output/'STRAIN_SUMMARY.json',summary)
    if sources is not None:save(a.output/'RELAXATION_SOURCES.json',sources)
if __name__=='__main__':main()
