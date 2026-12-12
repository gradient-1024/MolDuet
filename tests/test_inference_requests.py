"""Portable EMA loading and reproducible request identities."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from molduet.inference_state import require_final_ema
from molduet.batch_generate import load_requests
from scripts.build_sampling_requests import build


class FinalEMATests(unittest.TestCase):
    def state(self):
        config={'stages':[{'max_steps':12000},{'max_steps':18000}]}
        state=dict(format='test',purpose='inference',config=config,behavior={'a':1},
                   loss_config={'loss':1},stage=1,next_step=18000,complete=True,ema={'weight':[1]})
        args=dict(version='test',purpose='inference',behavior={'a':1},loss_config={'loss':1})
        return state,config,args

    def test_inference_does_not_require_training_state(self):
        state,config,args=self.state()
        self.assertEqual(require_final_ema(state,config,**args),state['ema'])
        state.update(world=2,bindings={},rng=[],optimizer={})
        self.assertEqual(require_final_ema(state,config,**args),state['ema'])

    def test_wrong_or_incomplete_checkpoint_rejected(self):
        state,config,args=self.state()
        for field,value in [('stage',0),('next_step',17999),('complete',False),
                            ('ema',{}),('format','other'),('purpose','other'),
                            ('behavior',{}),('loss_config',{})]:
            bad=copy.deepcopy(state);bad[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                require_final_ema(bad,config,**args)


class RequestTests(unittest.TestCase):
    def fixture(self,root):
        p=root/'data/A100/native_inputs/TEST_A001/input.pt'
        p.parent.mkdir(parents=True);p.write_bytes(b'pocket tensors')
        index=[dict(pair_index=0,atom_count=34,input_pt=p.relative_to(root).as_posix(),
                    endpoints=['DDF_E0154','DDF_E0225'])]
        (root/'data/A100/pairs.json').write_text(json.dumps(index))
        return build(root,'A100',samples_per_pair=2)

    def test_relocated_requests_keep_digest_and_rng_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);rows=self.fixture(root)
            self.assertEqual(rows[0]['condition_id'],'DDF_E0154__DDF_E0225__N34')
            self.assertEqual([r['replicate'] for r in rows],[0,1])
            path=root/'requests.json';path.write_text(json.dumps(rows))
            self.assertEqual(load_requests(path,root),rows)
            source=root/rows[0]['input_path'];source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):load_requests(path,root)

    def test_invalid_and_duplicated_requests_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);rows=self.fixture(root);path=root/'requests.json'
            for field,value in [('input_path','../escape'),('input_path','C:/data/input.pt'),
                                ('request_id','../escape'),('atom_count',0),('replicate',-1),
                                ('input_sha256','bad')]:
                bad=copy.deepcopy(rows);bad[0][field]=value;path.write_text(json.dumps(bad))
                with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                    load_requests(path,root)
            for field in ['request_id','replicate']:
                bad=copy.deepcopy(rows);bad[1][field]=bad[0][field];path.write_text(json.dumps(bad))
                with self.subTest(field=field),self.assertRaises(ValueError):load_requests(path,root)


if __name__=='__main__':unittest.main()
