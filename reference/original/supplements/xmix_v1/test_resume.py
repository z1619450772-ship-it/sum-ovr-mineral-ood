"""Regression: weights_only checkpoints, exact epoch resume and cache allowlist."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch
from run_xmix import train_head
from mineral_ftof.models import LinearHead
from common import load_torch
from xmix_cache import locate


class QuietProgress:
    def __init__(self, interrupt=False):
        self.interrupt = interrupt

    def update(self, stage, **fields):
        if self.interrupt and stage == 'head_epoch_complete' and fields['epoch'] == 1:
            raise RuntimeError('SIMULATED_INTERRUPTION_AFTER_COMMIT')


class ResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        torch.manual_seed(991)
        rng = np.random.default_rng(991)
        self.data = {
            'train_id':{'features':rng.normal(size=(72,768)).astype(np.float32), 'labels':np.arange(72)%36},
            'train_aux':{'features':rng.normal(size=(40,768)).astype(np.float32),
                         'names':np.array(['a']*10+['b']*30)}}
        self.initial = {k:v.detach().clone() for k,v in LinearHead(768,36).state_dict().items()}
        self.args = SimpleNamespace(device='cpu', epochs=2, batch_size=32)

    def test_epoch_interruption_resume_bitwise_identical(self):
        with tempfile.TemporaryDirectory(prefix='xmix_resume_test_', dir='/tmp') as tmp:
            root = Path(tmp)
            reference,h1 = train_head('last_uniform',self.data,self.initial,root/'continuous',
                'unit-resume','fold1',self.args,QuietProgress())
            with self.assertRaisesRegex(RuntimeError, 'SIMULATED_INTERRUPTION'):
                train_head('last_uniform',self.data,self.initial,root/'resumed',
                    'unit-resume','fold1',self.args,QuietProgress(True))
            saved = load_torch(root/'resumed/latest.pt')  # weights_only=True, not unsafe pickle fallback.
            self.assertEqual(saved['epoch'],1)
            self.assertIs(type(saved['history'][0]['loss']),float)
            resumed,h2 = train_head('last_uniform',self.data,self.initial,root/'resumed',
                'unit-resume','fold1',self.args,QuietProgress())
            for k,v in reference.state_dict().items():
                self.assertTrue(torch.equal(v,resumed.state_dict()[k]),k)
            for a,b in zip(h1,h2):
                for key in ('loss','id_loss','aux_loss','optimizer_steps','id_order_sha256','aux_order_sha256'):
                    self.assertEqual(a[key],b[key],key)

    def test_wrong_checkpoint_provenance_rejected(self):
        with tempfile.TemporaryDirectory(prefix='xmix_token_test_', dir='/tmp') as tmp:
            root = Path(tmp)
            train_head('last_uniform',self.data,self.initial,root,'good-token','fold1',self.args,QuietProgress())
            with self.assertRaisesRegex(RuntimeError, 'provenance'):
                train_head('last_uniform',self.data,self.initial,root,'bad-token','fold1',self.args,QuietProgress())

    def test_features_outside_bank_rejected(self):
        banks = {'train_id':{'lookup':{'ID/a/train.jpg':0}}}
        with self.assertRaisesRegex(RuntimeError, 'outside'):
            locate(banks, {'paths':np.array(['Test_OOD/b/heldout.jpg'])})


if __name__ == '__main__':
    unittest.main()
