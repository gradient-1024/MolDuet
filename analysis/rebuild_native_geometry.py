"""Rebuild G01--G08 and their evidence from published native binaries and receptor PDBs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path, PurePosixPath
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from molduet.naming import model_key, panel_key
import re
import zipfile
import numpy as np
from rdkit import Chem, RDLogger, rdBase
from benchmark_policy import load_policy, validate_attempt_grid
from current_inputs import compare
from native_distance_geometry import (evaluate_distance_geometry, PROTOCOL as DG_PROTOCOL,
                                      BOUNDS_PARAMETERS)
from native_geometry import (evaluate_planarity, AROMATIC_SMARTS, DOUBLE_GROUP_SMARTS,
                             FLATNESS_THRESHOLD)
from native_receptor_geometry import (require_runtime, prepare_receptor, evaluate_receptor_geometry,
                                      PARAMETERS as RECEPTOR_PARAMETERS, PROTOCOL as RECEPTOR_PROTOCOL)

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL='native_geometry_eight_checks_v1'
CHECKS=['bond_lengths','bond_angles','internal_steric_clash','aromatic_ring_flatness',
        'double_bond_flatness','protein-ligand_maximum_distance',
        'minimum_distance_to_protein','volume_overlap_with_protein']


class ScientificFiles:
    """Read repository-relative scientific files, extracted or in selected assets."""
    PREFIXES=(('results/structures/','native_structures.zip'),
              ('data/evaluation_inputs/','receptors_references_alignment.zip'),
              ('results/current/','current_metrics.zip'))

    def __init__(self,root,asset_dir=None):
        self.root=Path(root).resolve();self.asset_dir=Path(asset_dir).resolve() if asset_dir else None
        self.manifest=json.loads((ROOT/'release_assets.json').read_text('utf-8'));self.archives={}
        self.extracted={prefix:(self.root/prefix).is_dir() for prefix,_ in self.PREFIXES}

    def location(self,name):
        pure=PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or '\\' in name or ':' in name:
            raise ValueError('Expected a repository-relative scientific path')
        path=self.root/name
        for prefix,asset in self.PREFIXES:
            if name.startswith(prefix):
                if self.extracted[prefix] and path.is_file():
                    resolved=path.resolve()
                    if not resolved.is_relative_to(self.root):raise ValueError('Scientific path escapes data root')
                    return resolved,None
                if asset not in self.archives:
                    spec=next(a for a in self.manifest['assets'] if a['name']==asset)
                    archive=(self.asset_dir/asset if self.asset_dir else
                             self.root/'downloads'/spec.get('release_tag',self.manifest['tag'])/asset)
                    if not archive.is_file():raise FileNotFoundError(f'Extract or supply {asset}: {name}')
                    z=zipfile.ZipFile(archive)
                    if len(z.namelist())!=len(set(z.namelist())):raise ValueError('Duplicate archive members')
                    self.archives[asset]=z
                member=name[len(prefix):]
                self.archives[asset].getinfo(member)
                return self.archives[asset],member
        raise FileNotFoundError(name)

    def read(self,name):
        source,member=self.location(name)
        return source.read_bytes() if member is None else source.read(member)

    def close(self):
        for archive in self.archives.values():archive.close()
        self.archives.clear()


def read_json(path):return json.loads(Path(path).read_text('utf-8-sig'))


def validated_rows(rows,pairs,routes,affinity):
    policy=load_policy()
    models={r['attempt_prefix'] for r in routes['routes'] if r['paired_native_endpoint']}
    expected={(p,m) for p in policy['panels'] for m in models}
    if {(r['dataset'],r['model']) for r in rows}!=expected:
        raise ValueError('Native input must contain every scheduled paired-native method/panel')
    validate_attempt_grid([dict(r,evaluation_population=policy['generation_population']) for r in rows],policy)
    ids=set()
    for r in rows:
        expected_id=f"{r['model']}__{r['dataset']}_p{r['pair']:03d}_r{r['replicate']:03d}"
        if r['id']!=expected_id or r['id'] in ids:raise ValueError('Duplicate or mismatched attempt identifier')
        ids.add(r['id'])
        if type(r['chemical_valid']) is not bool:raise ValueError('Chemical validity must be Boolean')
    index={}
    for p in pairs:
        key=(p['dataset'],p['pair'])
        if key in index or len(p['receptors'])!=2 or any(not re.fullmatch(r'target_\d+',t) for t in p['receptors']):
            raise ValueError('Duplicate pair or invalid receptor identifiers')
        index[key]=p['receptors']
    required={(p,i) for p in policy['panels'] for i in range(policy[p]['pairs'])}
    if set(index)!=required:raise ValueError('Pair/receptor index must cover every benchmark pair exactly')
    source={r['id']:r for r in affinity}
    if len(source)!=len(affinity):raise ValueError('Duplicate affinity attempt identifier')
    for r in rows:
        other=source.get(r['id'])
        if other is None or any(r[k]!=other[k] for k in ['dataset','model','pair','replicate','chemical_valid']):
            raise ValueError('Native and affinity populations differ: '+r['id'])
        if other['receptors']!=index[r['dataset'],r['pair']]:
            raise ValueError('Native and affinity receptor order differs: '+r['id'])
    return index


FILES=None


def initialize(root,asset_dir):
    global FILES
    require_runtime();RDLogger.DisableLog('rdApp.*')
    receptor.cache_clear()
    FILES=ScientificFiles(root,asset_dir)


@lru_cache(maxsize=8)
def receptor(target):
    path=f'data/evaluation_inputs/receptors/{target}/pdb.pdb'
    prep_path=f'data/evaluation_inputs/receptors/{target}/PREPARATION.json'
    prep=json.loads(FILES.read(prep_path))
    if not prep.get('success') or prep.get('pdb')!=path:raise ValueError('Receptor preparation/path mismatch: '+target)
    raw=FILES.read(path);mol=Chem.MolFromPDBBlock(raw.decode('utf-8'),**RECEPTOR_PARAMETERS['receptor_parse'])
    prepared=prepare_receptor(mol)
    return prepared,dict(target=target,path=path,
                         preparation=prep_path,coordinate_frame='prepared receptor PDB frame')


def calculate(task):
    row,targets=task;mid=row['id']
    out=dict(id=mid,dataset=row['dataset'],model=row['model'],pair=row['pair'],replicate=row['replicate'],
             rdkit=rdBase.rdkitVersion,dual_applicable=True,valid_connected=row['chemical_valid'],
             native_geometry=False,aggregate_protocol=PROTOCOL,sides=[])
    for side,target in enumerate(targets):
        path=f'results/structures/native/{mid}/side_{side}.bin'
        result=dict(native_side=side,target_side=side,valid=None,assessed=False,
                    source=dict(path=path),receptor=dict(target=target))
        if not row['chemical_valid']:
            result['unavailable_reason']='outside_chemical_valid_population'
            result['geometry']=dict.fromkeys(CHECKS)
            out['sides'].append(result);continue
        raw=FILES.read(path);mol=Chem.Mol(raw)
        if mol is None:raise ValueError('Unparseable native molecular binary: '+path)
        Chem.SanitizeMol(mol)
        if mol.GetNumConformers()!=1 or len(Chem.GetMolFrags(mol))!=1:
            raise ValueError('Expected one connected native conformer: '+path)
        xyz=mol.GetConformer().GetPositions().copy()
        if not np.isfinite(xyz).all():raise ValueError('Nonfinite native coordinates: '+path)
        dg=evaluate_distance_geometry(mol);flat=evaluate_planarity(mol)
        rec,meta=receptor(target);rg=evaluate_receptor_geometry(mol,rec)
        flags={**dg['flags'],'aromatic_ring_flatness':flat['aromatic_ring_flatness'],
               'double_bond_flatness':flat['double_bond_flatness'],**rg['flags']}
        assert set(flags)==set(CHECKS) and all(v is None or type(v) is bool for v in flags.values())
        assert np.array_equal(xyz,mol.GetConformer().GetPositions())
        result.update(valid=True,assessed=True,atoms=mol.GetNumAtoms(),
            source=dict(path=path,format='RDKit binary'),
            receptor=meta,geometry=flags,
            geometry_source=dict(protocol=PROTOCOL,checks=CHECKS,distance_geometry_protocol=DG_PROTOCOL,
                                 receptor_geometry_protocol=RECEPTOR_PROTOCOL,coordinate_changes=False,
                                 stereo_completeness_gate=False),
            all_eight_pass=all(v is True for v in flags.values()),
            all_eight_assessment=all(v is not None for v in flags.values()),
            geometry_evidence=flat,distance_geometry_evidence=dg['evidence'],
            receptor_geometry_evidence=rg['evidence'])
        out['sides'].append(result)
    out['native_geometry']=bool(row['chemical_valid'] and all(s['all_eight_pass'] for s in out['sides']))
    return out


def verify(records,reference):
    sides=0
    for mid,record in records.items():
        expected=reference[mid]
        if record['native_geometry']!=expected['native_geometry']:raise ValueError('Geometry membership differs: '+mid)
        if not record['valid_connected']:continue
        if len(record['sides'])!=2 or len(expected['sides'])!=2:raise ValueError('Expected two native sides: '+mid)
        for side,other in zip(record['sides'],expected['sides']):
            if side['native_side']!=other['native_side'] or side['target_side']!=other['target_side']:
                raise ValueError('Native/receptor side differs: '+mid)
            compare(side['geometry'],other['geometry'],mid+'/checks')
            for key in ['geometry_evidence','distance_geometry_evidence','receptor_geometry_evidence']:
                if key in other:compare(side[key],other[key],mid+'/'+key)
            sides+=1
    return sides


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--asset-dir',type=Path,help='Directory containing the three downloaded scientific ZIP assets')
    p.add_argument('--output',type=Path,required=True,help='New output directory')
    p.add_argument('--workers',type=int,default=min(8,os.cpu_count() or 1))
    p.add_argument('--model',action='append',type=model_key,help='Optional paired-native method name or internal key')
    p.add_argument('--dataset',type=panel_key,choices=['A100','R10'],metavar='{DP-M,DP-E}')
    p.add_argument('--verify-against',type=Path,help='Geometry records JSON used only after independent calculation')
    a=p.parse_args();require_runtime()
    if a.output.exists():p.error('--output must be new')
    if a.workers<1:p.error('--workers must be positive')
    files=ScientificFiles(a.root,a.asset_dir)
    rows=json.loads(files.read('results/current/native/NATIVE_ROWS.json'))
    index=validated_rows(rows,read_json(ROOT/'data/PAIR_RECEPTOR_INDEX.json'),read_json(ROOT/'data/DOCK_ROUTES.json'),
                         json.loads(files.read('results/current/affinity/attempts.json')))
    models={r['model'] for r in rows}
    if a.model and set(a.model)-models:p.error('Only paired-native model keys are eligible')
    selected=[r for r in rows if (not a.model or r['model'] in a.model) and (not a.dataset or r['dataset']==a.dataset)]
    selected.sort(key=lambda r:(r['dataset'],r['pair'],r['model'],r['replicate']))
    # Preflight every required raw molecular input and every exact receptor file.
    targets={t for r in selected if r['chemical_valid'] for t in index[r['dataset'],r['pair']]}
    print(f'Preflight: {len(selected)} attempts, {len(targets)} receptor PDBs.',flush=True)
    initialize(a.root,a.asset_dir)
    for i,target in enumerate(sorted(targets),1):
        receptor(target)
        if i%25==0 or i==len(targets):print(f'Receptor inputs: {i}/{len(targets)}',flush=True)
    for r in selected:
        if r['chemical_valid']:
            for s in (0,1):files.location(f"results/structures/native/{r['id']}/side_{s}.bin")
    print('All required native molecular inputs are present.',flush=True)
    files.close();FILES.close()
    tasks=[(r,index[r['dataset'],r['pair']]) for r in selected]
    records={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=initialize,initargs=(a.root,a.asset_dir)) as pool:
        for i,r in enumerate(pool.map(calculate,tasks,chunksize=8),1):
            records[r['id']]=r
            if i%250==0 or i==len(tasks):print(f'Geometry attempts: {i}/{len(tasks)}',flush=True)
    records=dict(sorted(records.items()))
    protocol=dict(protocol=PROTOCOL,rdkit='2024.03.4',checks=CHECKS,
        population='All scheduled attempts for paired-native methods; geometry is evaluated on chemically valid paired outputs',
        source='results/structures/native/{attempt_id}/side_{side}.bin',
        receptor_index='data/PAIR_RECEPTOR_INDEX.json',native_to_target_side=[0,1],
        distance_geometry=dict(protocol=DG_PROTOCOL,bounds_parameters=BOUNDS_PARAMETERS,
            bond_and_angle_bounds_factors=[0.75,1.25],nonbonded_lower_bound_factor=0.70,
            preprocessing='sanitize copy; clear stereo; assign from unchanged 3D; clean and force assignment; sanitize'),
        planarity=dict(maximum_absolute_plane_distance_A=FLATNESS_THRESHOLD,
            aromatic_SMARTS=list(AROMATIC_SMARTS),double_group_SMARTS=DOUBLE_GROUP_SMARTS,
            additional_units='Every noncumulated potential Bond_Double, both endpoints and all explicit heavy neighbours'),
        receptor_geometry=dict(protocol=RECEPTOR_PROTOCOL,**RECEPTOR_PARAMETERS),
        no_coordinate_transformation=True)
    a.output.mkdir(parents=True)
    for name,data in [('GEOMETRY_RECORDS.json',records),('GEOMETRY_PROTOCOL.json',protocol)]:
        (a.output/name).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
    print(f'Wrote {len(records)} attempt records.',flush=True)
    if a.verify_against:
        sides=verify(records,read_json(a.verify_against))
        print(f'G01--G08 and available coordinate evidence match for {sides} eligible sides.',flush=True)


if __name__=='__main__':main()
