"""Controls for coordinate-evidence admission and missingness."""
import sys,unittest,copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import native_metrics as nm
import native_secondary_metrics as secondary

class NativeEndpointTests(unittest.TestCase):
    def affinity(self,rows):
        return [dict((k,r[k]) for k in ('id','dataset','model','pair','replicate','chemical_valid')) |
                dict(scores=[-8.,-9.],reference_scores=[-7.,-8.],reference_complete=True,
                     raw_dual_Dock=True,raw_MaxVina=-8.,dual_Dock=True,MaxVina=-8.,DHA=True,
                     score_upper_bound_kcal_mol=20.) for r in rows]

    def grid(self):
        rr=[];gg={}
        for p in range(10):
            for k in range(32):
                mid=f'Full__R10_p{p:03d}_r{k:03d}'
                rr.append(dict(id=mid,dataset='R10',model='Full',pair=p,replicate=k,
                    chemical_valid=True,potential_stereo=False,native_geometry=True,raw_DHA=True,
                    dual_Dock=True,MaxVina=-8,identity_sides=['CC','CC'],stereo_complete_sides=[True,True],
                    unsupported_screen_reasons=[],tetra_centers=0,double_centers=0,
                    modes={m:dict(state='no_detected_potential_stereo') for m in nm.MODES}))
                gg[mid]=dict(sides=[dict(valid=True,geometry={f:True for f in nm.GEOMETRY_CHECKS},geometry_evidence=dict(protocol='absolute_plane_distance_and_explicit_potential_EZ_v1')) for _ in range(2)])
                for side in gg[mid]['sides']:
                    side['distance_geometry_evidence']=dict(protocol='native_DG_fresh_from_original_3D_v1',rdkit='2024.03.4',
                        checks={k:dict(passed=True) for k in ['bond_lengths','bond_angles','internal_steric_clash']})
                    side['receptor_geometry_evidence']=dict(protocol=nm.RG_PROTOCOL,rdkit='2024.03.4',
                        checks={k:dict(passed=True) for k in nm.RG_CHECKS})
        return rr,gg
    def test_geometry_records_override_cached_pass_and_unknown_is_not_hit(self):
        self.assertEqual(nm.MODES,['geometry_0','geometry_0.001','geometry_0.01'])
        rr,gg=self.grid();gg[rr[0]['id']]['sides'][0]['geometry']['double_bond_flatness']=None
        with patch.object(nm,'ci_pairs',return_value={}):out,summary=nm.native_endpoints(rr,gg,self.affinity(rr))
        self.assertTrue(all(set(r['modes'])==set(nm.MODES) for r in out))
        self.assertEqual({s['mode'] for s in summary},set(nm.MODES))
        self.assertFalse(out[0]['native_geometry'])
        self.assertTrue(out[0]['modes']['geometry_0']['StrictDHA'])
        self.assertFalse(out[0]['modes']['geometry_0']['JointHit'])
        self.assertTrue(out[1]['modes']['geometry_0']['UniqueJointHit'])
    def test_missing_planarity_evidence_rejected(self):
        rr,gg=self.grid();del gg[rr[0]['id']]['sides'][0]['geometry_evidence']
        with self.assertRaisesRegex(AssertionError,'Missing per-group and per-unit planarity evidence'):
            nm.native_endpoints(rr,gg,self.affinity(rr))

    def test_affinity_rejection_overrides_cached_hits_before_native_aggregation(self):
        rr,gg=self.grid();affinity=self.affinity(rr)
        affinity[0].update(scores=[27.608,-9.036],raw_MaxVina=27.608,
                           dual_Dock=False,MaxVina=None,DHA=False)
        with patch.object(nm,'ci_pairs',return_value={}):
            out,summary=nm.native_endpoints(rr,gg,affinity)
        self.assertFalse(out[0]['raw_DHA'])
        self.assertFalse(out[0]['modes']['geometry_0']['StrictDHA'])
        self.assertFalse(out[0]['modes']['geometry_0']['JointHit'])
        self.assertEqual(out[0]['raw_MaxVina'],27.608)
        self.assertTrue(all(s['StrictDHA']==319 and s['JointHit']==319 for s in summary))
    def test_receptor_flags_require_matching_coordinate_evidence(self):
        rr,gg=self.grid();side=gg[rr[0]['id']]['sides'][0]
        del side['receptor_geometry_evidence']
        with self.assertRaisesRegex(AssertionError,'Missing receptor-coordinate geometry evidence'):
            nm.native_endpoints(rr,gg,self.affinity(rr))
        rr,gg=self.grid();side=gg[rr[0]['id']]['sides'][0]
        side['receptor_geometry_evidence']['checks'][nm.RG_CHECKS[0]]['passed']=False
        with self.assertRaisesRegex(AssertionError,'Receptor check differs from coordinate evidence'):
            nm.native_endpoints(rr,gg,self.affinity(rr))
    def test_unknown_not_reported_as_geometric_failure(self):
        rr,gg=self.grid();rr2=[];g2={}
        # All required groups, but the three-value perturbations only affect Full/R10.
        for ds in ['A100','R10']:
            for model in secondary.MODELS:
                for src in rr[:3]:
                    r=copy.deepcopy(src);r.update(id=model+'__'+ds+src['id'].split('R10')[1],dataset=ds,model=model)
                    rr2.append(r);g2[r['id']]=copy.deepcopy(gg[src['id']])
        target=[r for r in rr2 if r['dataset']=='R10' and r['model']=='Full']
        g2[target[0]['id']]['sides'][0]['geometry']['double_bond_flatness']=None
        g2[target[1]['id']]['sides'][0]['geometry']['double_bond_flatness']=False
        with patch.object(secondary,'draws',side_effect=lambda n:np.ones((4,n),dtype=int)):
            summaries,_=secondary.geometry_and_pose_binary(rr2,[],g2)
        s=next(x for x in summaries if (x['dataset'],x['model'],x['check'])==('R10','Full','double_bond_flatness'))
        self.assertEqual((s['valid_pairs'],s['assessable_pairs'],s['failed_pairs'],s['missing_check_pairs'],s['success_pairs']),(3,2,1,1,1))
        self.assertEqual(s['failure_conditional_assessable']['estimate'],.5)

if __name__=='__main__':unittest.main()
