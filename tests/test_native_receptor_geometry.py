"""Coordinate, receptor-selection and boundary controls for G06--G08."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
import numpy as np
from rdkit import Chem
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
from native_receptor_geometry import (prepare_receptor,evaluate_receptor_geometry,
                                     receptor_indices,KEYS,atom_subset)
from rebuild_native_geometry import ScientificFiles,validated_rows
from benchmark_policy import load_policy


def molecule(elements,coordinates,residues=None,hetero=None):
    m=Chem.RWMol()
    for i,element in enumerate(elements):
        a=Chem.Atom(element)
        if residues is not None and residues[i] is not None:
            info=Chem.AtomPDBResidueInfo();info.SetResidueName(residues[i])
            info.SetIsHeteroAtom(bool(hetero and hetero[i]));a.SetMonomerInfo(info)
        m.AddAtom(a)
    conf=Chem.Conformer(len(elements));conf.Set3D(True)
    for i,xyz in enumerate(coordinates):conf.SetAtomPosition(i,xyz)
    m.AddConformer(conf);return m.GetMol()


class ReceptorGeometryTests(unittest.TestCase):
    def test_selection_matches_vendored_atom_policy(self):
        m=molecule(['C','C','O','Zn','C','C','H','P'],np.zeros((8,3)),
                   ['ALA','LIG','HOH',' ZN',None,'SO4','ALA','ATP'],[False,True,True,True,False,True,False,True])
        path=Path(__file__).resolve().parents[1]/'upstream/flowr_root/posebusters/tools/protein.py'
        spec=importlib.util.spec_from_file_location('pb_protein_selection',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        expected=[i for i,v in enumerate(module.get_atom_type_mask(m,{'hydrogens','organic_cofactors','inorganic_cofactors','waters'})) if v]
        self.assertEqual(receptor_indices(m),expected)
        self.assertEqual(expected,[0,1,7])

    def test_cutoffs_and_empty_neighbourhood(self):
        lig=molecule(['C'],[(0.,0.,0.)])
        for x,expected in [(2.54,[True,False]),(2.55,[True,True]),(5.,[True,True]),(5.00001,[False,True]),(20.,[False,True])]:
            rec=prepare_receptor(molecule(['C'],[(x,0.,0.)],['ALA']))
            result=evaluate_receptor_geometry(lig,rec)
            self.assertEqual([result['flags'][k] for k in KEYS[:2]],expected)
        self.assertEqual(result['flags'][KEYS[2]],True)
        self.assertEqual(result['evidence']['checks'][KEYS[2]]['overlap'],0.)
        empty=prepare_receptor(molecule(['O'],[(0.,0.,0.)],['HOH']))
        self.assertEqual(list(evaluate_receptor_geometry(lig,empty)['flags'].values()),[False,True,True])

    def test_distances_match_brute_force_and_preserve_inputs(self):
        lig=molecule(['C','N','O'],[(0,0,0),(1,2,0),(-2,0,1)])
        recmol=molecule(['C','N','S'],[(3,0,0),(1,4,0),(20,0,0)],['ALA']*3)
        rec=prepare_receptor(recmol);x=lig.GetConformer().GetPositions().copy();y=recmol.GetConformer().GetPositions().copy()
        result=evaluate_receptor_geometry(lig,rec)
        d=np.linalg.norm(x[:,None]-y[None,:],axis=-1);near=d.min(0)<=6
        p=Chem.GetPeriodicTable();r1=np.array([p.GetRvdw(a.GetAtomicNum()) for a in lig.GetAtoms()]);r2=np.array([p.GetRvdw(a.GetAtomicNum()) for a in recmol.GetAtoms()])
        ratios=d[:,near]/(r1[:,None]+r2[near][None,:])
        self.assertAlmostEqual(result['evidence']['checks'][KEYS[0]]['nearest_pair']['distance_A'],d.min())
        self.assertEqual(result['evidence']['checks'][KEYS[1]]['clash_pair_count'],int((ratios<.75).sum()))
        np.testing.assert_array_equal(x,lig.GetConformer().GetPositions())
        np.testing.assert_array_equal(y,recmol.GetConformer().GetPositions())
        close=molecule(['C'],[(0,0,0)],['ALA'])
        overlap=evaluate_receptor_geometry(molecule(['C'],[(0,0,0)]),prepare_receptor(close))
        self.assertFalse(overlap['flags'][KEYS[2]])
        self.assertAlmostEqual(overlap['evidence']['checks'][KEYS[2]]['overlap'],1.)

    def test_nonfinite_ligand_is_unassessable(self):
        rec=prepare_receptor(molecule(['C'],[(0,0,0)],['ALA']))
        lig=molecule(['C'],[(float('nan'),0,0)])
        self.assertTrue(all(v is None for v in evaluate_receptor_geometry(lig,rec)['flags'].values()))

    def test_data_paths_cannot_escape_root(self):
        files=ScientificFiles(Path(__file__).resolve().parents[1])
        for path in ['../molecule.bin','C:/molecule.bin','/molecule.bin','x\\molecule.bin']:
            with self.assertRaises(ValueError):files.read(path)

    def test_extracted_and_archived_inputs_have_identical_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);assets=root/'assets';assets.mkdir()
            relative='results/structures/native/Full__R10_p000_r000/side_0.bin'
            with zipfile.ZipFile(assets/'native_structures.zip','w') as z:
                z.writestr('native/Full__R10_p000_r000/side_0.bin',b'molecular-object')
            files=ScientificFiles(root,assets)
            self.assertEqual(files.read(relative),b'molecular-object')
            with self.assertRaises(KeyError):files.read(relative.replace('r000','r001'))
            files.close()
            path=root/relative;path.parent.mkdir(parents=True);path.write_bytes(b'molecular-object')
            self.assertEqual(ScientificFiles(root).read(relative),b'molecular-object')

    def test_attempt_and_receptor_assignment_checks(self):
        policy=load_policy();rows=[];pairs=[];affinity=[]
        routes=dict(routes=[dict(attempt_prefix='Full',paired_native_endpoint=True)])
        for dataset in policy['panels']:
            for pair in range(policy[dataset]['pairs']):
                receptors=['target_000','target_001']
                pairs.append(dict(dataset=dataset,pair=pair,receptors=receptors))
                for replicate in range(policy[dataset]['attempts_per_pair']):
                    r=dict(id=f'Full__{dataset}_p{pair:03d}_r{replicate:03d}',model='Full',
                           dataset=dataset,pair=pair,replicate=replicate,chemical_valid=True)
                    rows.append(r);affinity.append(dict(r,receptors=receptors))
        validated_rows(rows,pairs,routes,affinity)
        altered=[dict(affinity[0],receptors=['target_001','target_000'])]+affinity[1:]
        with self.assertRaisesRegex(ValueError,'receptor order differs'):validated_rows(rows,pairs,routes,altered)
        altered=[dict(affinity[0],chemical_valid=False)]+affinity[1:]
        with self.assertRaisesRegex(ValueError,'populations differ'):validated_rows(rows,pairs,routes,altered)
        altered=[dict(rows[0],id='Full__A100_p000_r999')]+rows[1:]
        with self.assertRaisesRegex(ValueError,'attempt identifier'):validated_rows(altered,pairs,routes,affinity)


if __name__=='__main__':unittest.main()
