"""Recompute molecular properties on all chemically valid frozen attempts.

No sampling, embedding, docking, protonation, stereo-completeness admission, or
SMILES round trip is performed on generated molecular objects. Read
--help for the explicit scientific input files. Run with RDKit 2024.03.4 and the frozen RDKit SA scorer
supplied in the molecular-object archive. Molecular admission is independent of Dock score availability.
"""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
import csv
import json
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from molduet.naming import MODEL_NAMES, PANEL_NAMES
import statistics
import sys
import zipfile

import numpy as np
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import Crippen, Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

PROPERTIES = ('QED', 'SA_raw', 'MW', 'logP', 'TPSA', 'heavy_atoms', 'rotatable_bonds')
MODELS = {'Full', 'FuseDiff', 'DualDiff', 'SimpleFusion', 'N1', 'N2', 'N3', 'LateFusion', 'LaMGen'}
PAIRED = {'Full', 'FuseDiff', 'N1', 'N3', 'LateFusion'}
DISPLAY = MODEL_NAMES
FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def save(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')



def connectivity(m):
    # Unlike isomericSmiles=False, this preserves isotopes while removing stereo.
    c = Chem.Mol(m)
    Chem.RemoveStereochemistry(c)
    return Chem.MolToSmiles(c, canonical=True, isomericSmiles=True)


def scaffold(m):
    c = MurckoScaffold.GetScaffoldForMol(m)
    return connectivity(c) if c.GetNumAtoms() else '[ACYCLIC]'


def stereo(m):
    p = list(Chem.FindPotentialStereo(m))
    unknown = sum(str(s.specified) != 'Specified' for s in p)
    return dict(identity=Chem.MolToSmiles(m, canonical=True, isomericSmiles=True),
                rdkit_supported_potential_stereo=len(p), rdkit_supported_unspecified_stereo=unknown, rdkit_supported_units_complete=(unknown == 0))


def perceive(m):
    c = Chem.Mol(m)
    if c.GetNumConformers():
        Chem.RemoveStereochemistry(c)
        Chem.AssignStereochemistryFrom3D(c, replaceExistingTags=True)
        Chem.AssignStereochemistry(c, cleanIt=True, force=True)
        return c, 'fresh_3D_assignment'
    Chem.AssignStereochemistry(c, cleanIt=True, force=True)
    return c, 'recorded_graph_no_conformer'


def describe(m, sascorer):
    return dict(QED=float(QED.qed(m)), SA_raw=float(sascorer.calculateScore(m)),
                MW=float(Descriptors.MolWt(m)), logP=float(Crippen.MolLogP(m)),
                TPSA=float(rdMolDescriptors.CalcTPSA(m)), heavy_atoms=m.GetNumHeavyAtoms(),
                rotatable_bonds=rdMolDescriptors.CalcNumRotatableBonds(m))


def summarize_values(values):
    if not values:
        return dict(n=0, mean=None, median=None, sd=None, minimum=None, maximum=None)
    return dict(n=len(values), mean=math.fsum(values)/len(values), median=statistics.median(values),
                sd=statistics.stdev(values) if len(values)>1 else 0.0,
                minimum=min(values), maximum=max(values))


def diversity(keys, fps):
    ff = [fps[k] for k in keys]
    n = len(ff)
    if not n:
        return dict(n=0, offdiagonal=None, including_diagonal_N2=None)
    # Exact double-precision upper triangle, not an approximate sampled estimate.
    similarity = math.fsum(math.fsum(DataStructs.BulkTanimotoSimilarity(f, ff[:i]))
                          for i, f in enumerate(ff) if i)
    off = 1 - similarity/(n*(n-1)/2) if n > 1 else None
    all_pairs = 1 - (n + 2*similarity)/(n*n)
    return dict(n=n, offdiagonal=off, including_diagonal_N2=all_pairs)


def pool_summary(rows, fps, train_keys, train_scaffolds, snn):
    valid = [r for r in rows if r['chemical_valid']]
    unique = {}
    for r in valid:
        unique.setdefault(r['connectivity'], r)
    by_graph = defaultdict(list)
    for r in valid: by_graph[r['connectivity']].append(r)
    # Descriptive means of a deduplicated graph must not silently depend on its
    # arbitrary representative. All duplicate graph properties are checked.
    duplicate_variation = []
    for key, group in by_graph.items():
        delta = {k:max(r['properties'][k] for r in group)-min(r['properties'][k] for r in group) for k in PROPERTIES}
        if any(abs(v)>1e-8 for v in delta.values()):
            duplicate_variation.append(dict(connectivity=key, ids=[r['id'] for r in group], ranges=delta))
    recorded = {r['recorded']['identity'] for r in valid}
    complete = [r for r in valid if r['stereo_analysis']['rdkit_supported_units_complete']]
    comp_unique = {r['stereo_analysis']['identity'] for r in complete}
    scaffold_set = {r['scaffold'] for r in unique.values()}
    novelty = len(set(unique) - train_keys)
    ds = diversity(list(unique), fps)
    da = diversity([r['connectivity'] for r in valid], fps)
    return dict(attempts=len(rows), chemical_valid=len(valid), validity=len(valid)/len(rows) if rows else None,
                unique_connectivity=len(unique), uniqueness_connectivity=len(unique)/len(valid) if valid else None,
                unique_scaffolds=len(scaffold_set), acyclic_valid=sum(r['scaffold']=='[ACYCLIC]' for r in valid),
                unique_recorded_label_keys=len(recorded),
                supported_RDKit_units_complete_attempts=len(complete), unique_complete_supported_label_keys=len(comp_unique),
                unique_complete_supported_label_fraction=len(comp_unique)/len(complete) if complete else None,
                duplicate_graph_property_variations=duplicate_variation,
                paired_native_valid=sum('branchAB_connectivity_equal' in r for r in valid),
                branchAB_connectivity_differences=sum(r.get('branchAB_connectivity_equal') is False for r in valid),
                branchAB_property_difference_counts={k:sum(abs(r['properties'][k]-r['branchB_properties'][k])>1e-8
                    for r in valid if 'branchB_properties' in r) for k in PROPERTIES},
                SA_fresh_3D_sensitivity=summarize_values([r['properties_fresh_3D']['SA_raw'] for r in valid]),
                SA_recorded_vs_fresh3D_differences=sum(abs(r['properties']['SA_raw']-r['properties_fresh_3D']['SA_raw'])>1e-8 for r in valid),
                novelty_connectivity_count=novelty,
                novelty_connectivity_fraction=novelty/len(unique) if unique else None,
                novelty_scaffold_count=len(scaffold_set-train_scaffolds),
                novelty_scaffold_fraction=len(scaffold_set-train_scaffolds)/len(scaffold_set) if scaffold_set else None,
                nearest_training_similarity_unique=summarize_values([snn[k] for k in unique]),
                diversity_connectivity_unique=ds, diversity_all_valid_attempts=da,
                properties_attempt_weighted={k:summarize_values([r['properties'][k] for r in valid]) for k in PROPERTIES},
                properties_connectivity_unique={k:summarize_values([r['properties'][k] for r in unique.values()]) for k in PROPERTIES})


def flatten_summary(s):
    d = {k:v for k,v in s.items() if not isinstance(v,(dict,list))}
    for k in PROPERTIES:
        d['mean_'+k] = s['properties_attempt_weighted'][k]['mean']
        d['unique_mean_'+k] = s['properties_connectivity_unique'][k]['mean']
    d['IntDiv_attempt_N2'] = s['diversity_all_valid_attempts']['including_diagonal_N2']
    d['IntDiv_unique_offdiagonal'] = s['diversity_connectivity_unique']['offdiagonal']
    d['SNN_unique_mean'] = s['nearest_training_similarity_unique']['mean']
    return d


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f, fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-archive', type=Path, required=True)
    p.add_argument('--current-archive', type=Path, required=True)
    p.add_argument('--candidate-rows', type=Path, required=True)
    p.add_argument('--training', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args=p.parse_args()
    assert rdBase.rdkitVersion == '2024.03.4', rdBase.rdkitVersion
    RDLogger.DisableLog('rdApp.*')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.current_archive) as z:
        for name in ['sa_score/__init__.py','sa_score/sascorer.py','sa_score/fpscores.pkl.gz','sa_score/LICENSE']:
            q=out/name;q.parent.mkdir(exist_ok=True);q.write_bytes(z.read(name))
    sys.path.insert(0,str(out.resolve()))
    from sa_score import sascorer
    candidates=[r for r in load(args.candidate_rows) if r['model'] in MODELS]
    from benchmark_policy import load_policy
    expected=load_policy()['total_attempts']
    assert len(candidates)==expected and len({r['id'] for r in candidates})==expected
    validation=Counter(); rows=[]; fps={}; mols={}
    with zipfile.ZipFile(args.native_archive) as nz, zipfile.ZipFile(args.current_archive) as cz:
        ga= json.loads(cz.read('GraphGA/FINAL_RESULTS.json'))['rows']
        for r in ga:
            candidates.append(dict(id=r['id'], dataset='R10', model='GraphGA', pair=r['pair_index'],
                                   replicate=r['slot_index'], chemical_valid=r['molecular_valid']))
        assert len(ga)==320
        for ix,c in enumerate(sorted(candidates,key=lambda r:r['id'])):
            mid=c['id'];model=c['model'];valid=bool(c['chemical_valid'])
            r={k:c[k] for k in ['id','model','dataset','pair','replicate']}
            r.update(display_model=DISPLAY.get(model,model), chemical_valid=valid,
                     cohort='post_search_selected' if model=='GraphGA' else 'fixed_generation_attempts',
                     descriptor_branch='A' if model in PAIRED else 'single_graph')
            if model=='DualDiff':
                pre=f'DualDiff/{mid}/';meta=json.loads(cz.read(pre+'DECODE.json'))
                assert meta['molecular_valid']==valid
                r['official_N4_charge_repair']=bool(meta.get('official_N4_charge_repair'))
                raw=cz.read(pre+'molecule_0.bin') if valid else None
                source='current_official_decode_V3'
            elif model=='LaMGen':
                raw=cz.read(f'LaMGen/{mid}/graph.rdkit.bin') if valid else None
                source='generated_SMILES_graph'
            elif model=='GraphGA':
                raw=cz.read(f'GraphGA/{mid}/identity.rdkit.bin') if valid else None
                source='post_search_retained_identity'
            else:
                raw=nz.read(f'native/{mid}/side_0.bin') if valid else None
                source='original_native_archive'
            r['molecule_source']=source
            if not valid:
                rows.append(r);continue
            m=Chem.Mol(raw);assert m is not None;Chem.SanitizeMol(m)
            assert m.GetNumAtoms()>0
            r['recorded']=stereo(m)
            pm,method=perceive(m)
            r['stereo_analysis']=dict(stereo(pm), assignment_source=method)
            r['connectivity']=connectivity(m);r['scaffold']=scaffold(m)
            assert connectivity(pm)==r['connectivity'], (mid,'3D assignment changed graph')
            r['properties']=describe(m,sascorer)
            r['properties_fresh_3D']=describe(pm,sascorer)
            r['SA_raw_object']=r['properties']['SA_raw']
            r['SA_3d_reperceived']=r['properties_fresh_3D']['SA_raw']
            r['SA_chiral_centres_raw']=len(Chem.FindMolChiralCenters(m,includeUnassigned=True))
            r['SA_chiral_centres_3d_reperceived']=len(Chem.FindMolChiralCenters(pm,includeUnassigned=True))
            r['explicit_hydrogen_atoms']=sum(a.GetAtomicNum()==1 for a in m.GetAtoms())
            r['formal_charge']=sum(a.GetFormalCharge() for a in m.GetAtoms())
            r['isotopic_atoms']=sum(a.GetIsotope()!=0 for a in m.GetAtoms())
            r['components']=len(Chem.GetMolFrags(m))
            validation['valid_objects_parsed_sanitized']+=1
            validation['multicomponent_valid']+=int(r['components']>1)
            validation['isotope_bearing_valid']+=int(r['isotopic_atoms']>0)
            validation['explicit_hydrogen_bearing_valid']+=int(r['explicit_hydrogen_atoms']>0)
            if model in {'DualDiff','GraphGA'}:
                receipt=meta if model=='DualDiff' else json.loads(cz.read(f'GraphGA/{mid}/result.json'))
                assert all(abs(r['properties'][k]-receipt['properties'][k])<1e-8 for k in PROPERTIES),mid
                validation['current_source_all_properties_exact']+=1
            if model in PAIRED:
                mb=Chem.Mol(nz.read(f'native/{mid}/side_1.bin'));Chem.SanitizeMol(mb)
                r['branchB_connectivity']=connectivity(mb)
                r['branchAB_connectivity_equal']=r['branchB_connectivity']==r['connectivity']
                r['branchB_properties']=describe(mb,sascorer)
            key=r['connectivity']
            if key not in fps:
                fps[key]=FPGEN.GetFingerprint(m);mols[key]=Chem.Mol(m)
            rows.append(r)
            if ix%1000==0: print('objects',ix,'valid',validation['valid_objects_parsed_sanitized'],flush=True)
    # No generated molecule is recreated from SMILES. Only the frozen training
    # reference is supplied as identities, and is parsed once for comparison.
    training=load(args.training); train={};train_scaffolds=set()
    for t in training['molecules']:
        m=Chem.MolFromSmiles(t['identity']);assert m is not None
        train.setdefault(connectivity(m),m);train_scaffolds.add(scaffold(m))
    train_fps=[FPGEN.GetFingerprint(m) for m in train.values()]
    snn={k:max(DataStructs.BulkTanimotoSimilarity(f,train_fps)) for k,f in fps.items()}
    groups=defaultdict(list)
    for r in rows:groups[r['dataset'],r['model']].append(r)
    summaries=[];pair_summaries=[]
    for (dataset,model),rr in sorted(groups.items()):
        s=pool_summary(rr,fps,set(train),train_scaffolds,snn)
        s.update(dataset=dataset,model=model,display_model=DISPLAY.get(model,model),
                 cohort='post_search_selected' if model=='GraphGA' else 'fixed_generation_attempts')
        prs=[]
        for pair in sorted({r['pair'] for r in rr}):
            ps=pool_summary([r for r in rr if r['pair']==pair],fps,set(train),train_scaffolds,snn)
            ps.update(dataset=dataset,model=model,pair=pair);prs.append(ps)
            pair_summaries.append(flatten_summary(ps))
        s['properties_per_pair_macro']={k:summarize_values([x['properties_attempt_weighted'][k]['mean'] for x in prs
                                                          if x['chemical_valid']]) for k in PROPERTIES}
        s['pairs_total']=len(prs);s['pairs_with_valid']=sum(x['chemical_valid']>0 for x in prs)
        s['diversity_per_pair_macro']=summarize_values([x['diversity_all_valid_attempts']['including_diagonal_N2'] for x in prs if x['chemical_valid']])
        s['diversity_unique_per_pair_macro']=summarize_values([x['diversity_connectivity_unique']['offdiagonal'] for x in prs if x['unique_connectivity']>1])
        summaries.append(s);print(PANEL_NAMES[dataset],DISPLAY.get(model,model),'valid',s['chemical_valid'],'unique',s['unique_connectivity'],flush=True)
    with (out/'attempts.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    save(out/'summary.json',dict(schema='molduet_chemical_metrics_v2',rdkit=rdBase.rdkitVersion,
         training_scope=training['scope'],training_recorded_identities=len(training['molecules']),
         training_unique_connectivities=len(train),training_unique_scaffolds=len(train_scaffolds),groups=summaries))
    write_csv(out/'summary.csv',[dict(flatten_summary(s),**{'macro_'+k:s['properties_per_pair_macro'][k]['mean'] for k in PROPERTIES}) for s in summaries])
    write_csv(out/'per_pair.csv',pair_summaries)
    print('COMPLETE',len(rows),'attempts',flush=True)


if __name__=='__main__': main()
