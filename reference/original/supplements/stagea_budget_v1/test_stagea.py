"""Synthetic CPU tests; a real DINOv2 GPU smoke is a separate action."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import contextlib
import copy
import hashlib
import io
import json
import random
import tempfile
import unittest
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from PIL import Image

from stagea_spec import setup, schedule_factor, epoch_order, epoch_seed, verify_output, digest, sha
from stagea_train import CheckedImages, guard_rows, seed_all, make_loader, train_teacher
from stagea_runner import paired_audit
from stagea_cache import validate_shard, extraction_batches
from weight_runtime import runtime


class RandomDataset(Dataset):
    def __len__(self):
        return 24
    def __getitem__(self, i):
        return torch.tensor([float(i), torch.rand(()).item(), np.random.random(), random.random()]), i % 3, str(i % 3), str(i)


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_a = nn.Linear(4, 6, bias=False)
        self.q_b = nn.Linear(6, 4, bias=False)
        self.dropout = nn.Dropout(.2)
    def forward(self, x):
        return self.q_b(self.dropout(torch.tanh(self.q_a(x))))


class StaticDataset(Dataset):
    def __init__(self, n):
        self.x = torch.randn(n, 4, generator=torch.Generator().manual_seed(918))
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        return self.x[i], i % 3, str(i % 3), str(i)


class StageATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.rt = runtime()

    def test_full_and_smoke_matrix(self):
        from stagea_spec import ARMS
        c = setup('full')
        teachers = len(c['seeds']) * len(c['budgets'])
        self.assertEqual(teachers, 4)
        self.assertEqual(sum(c['actual_epochs'][b] for b in c['budgets']) * len(c['seeds']), 48)
        self.assertEqual(teachers * len(c['folds']) * len(ARMS), 48)
        self.assertEqual(teachers * len(c['folds']) * sum(len(a.scores) for a in ARMS), 60)
        self.assertEqual(setup('smoke')['actual_epochs'], {8: 2, 16: 3})

    def test_schedule_endpoints_and_horizon(self):
        self.assertAlmostEqual(schedule_factor(80, 80, 10), 0.)
        self.assertAlmostEqual(schedule_factor(160, 160, 10), 0.)
        for i in range(10):
            self.assertEqual(schedule_factor(i, 80, 10), schedule_factor(i, 160, 10))
        self.assertNotEqual(schedule_factor(40, 80, 10), schedule_factor(40, 160, 10))
        with self.assertRaises(ValueError):
            schedule_factor(1, 1, 1)

    def test_orders_are_epoch_reproducible(self):
        a = epoch_order(121, 2027, 4)
        np.testing.assert_array_equal(a, epoch_order(121, 2027, 4))
        self.assertEqual(len(set(a)), 121)
        self.assertFalse(np.array_equal(a, epoch_order(121, 2027, 5)))

    def test_workers_and_augmentation_streams(self):
        for workers in (0, 2):
            def collect():
                seed_all(epoch_seed(2027, 2))
                dl, order = make_loader(RandomDataset(), 4, 2027, 2, workers, 'cpu', True)
                return torch.cat([x for x, _, _, _ in dl]), order
            a, ix = collect(); b, iy = collect()
            self.assertTrue(torch.equal(a, b))
            np.testing.assert_array_equal(ix, iy)

    def test_stageA_roles_closed(self):
        r = dict(role='train_id', relative_path='ID/A/a.jpg')
        guard_rows([r], ('train_id',))
        for bad in (dict(r, role='test_id'), dict(r, relative_path='../escape'),
                    dict(role='train_aux', relative_path='Train_OOD/A/a.jpg')):
            with self.assertRaises(RuntimeError):
                guard_rows([bad], ('train_id',))

    def test_image_byte_integrity(self):
        import stagea_train
        from torchvision.transforms import ToTensor
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'dataset_v23/ID/A/a.png'; path.parent.mkdir(parents=True)
            Image.new('RGB', (8, 8), color=(11, 80, 190)).save(path)
            data = path.read_bytes()
            row = dict(role='train_id', relative_path='ID/A/a.png', label='A', label_idx=0, bytes=len(data))
            with patch.object(stagea_train, 'PROJECT', root / 'project'):
                good = CheckedImages([row], ToTensor(), [hashlib.sha256(data).hexdigest()], ('train_id',))
                self.assertEqual(good[0][0].shape, (3, 8, 8))
                bad = CheckedImages([row], ToTensor(), ['0' * 64], ('train_id',))
                with self.assertRaises(RuntimeError):
                    bad[0]

    def test_compact_cache_schema(self):
        row = dict(label='A', label_idx=0, relative_path='ID/A/a.jpg')
        q = dict(labels=np.array([0]), names=np.array(['A']), paths=np.array(['ID/A/a.jpg']),
            image_sha256=np.array(['0' * 64]), last=np.ones((1, 768), np.float32), equal=np.ones((1, 768), np.float32))
        validate_shard(q, [row], q['image_sha256'])
        with self.assertRaises(RuntimeError):
            validate_shard({**q, 'equal': np.ones((1, 767), np.float32)}, [row], q['image_sha256'])

    def test_missing_cache_batches_and_shard_boundaries(self):
        ix, batches = extraction_batches(1025, [0, 1024], 64)
        self.assertEqual(len(ix), 513)
        self.assertEqual(len(batches), 9)
        self.assertEqual(sum(len(b) for b in batches), 513)
        np.testing.assert_array_equal(np.concatenate(batches), np.arange(513))
        for b in batches:
            self.assertEqual(len(set(ix[b] // 512)), 1)
        for bad in ([513], [512, 0], [0, 0]):
            with self.assertRaises(ValueError):
                extraction_batches(1025, bad, 64)
        ix, batches = extraction_batches(1025, [], 64)
        self.assertEqual((len(ix), len(batches)), (0, 0))

    def test_pairing_audit(self):
        record = dict(id_order_sha256='a', augmentation_epoch_seed=3, attempted_steps=9)
        a = dict(seed=2027, budget=8, initialization=dict(x=1), history=[record])
        b = dict(seed=2027, budget=16, initialization=dict(x=1), history=[record, record])
        self.assertTrue(paired_audit([a, b])['2027']['initialization_identical'])
        with self.assertRaises(RuntimeError):
            paired_audit([a, {**b, 'initialization': dict(x=2)}])

    def test_protocol_json_native_and_hash_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = json.loads(json.dumps(dict(configuration=setup('smoke'), source_hashes={}, reference_hashes={},
                final_test_read=False, v24_read=False, base_weights_trained=False)))
            out = Path(tmp) / ('smoke_' + digest(p)[:16]); out.mkdir()
            self.rt.freeze_json(out / 'protocol.json', p); self.rt.freeze_json(out / 'protocol.json', p)
            self.rt.write_json(out / 'value.json', dict(x=1))
            self.rt.write_json(out / 'COMPLETE.json', dict(protocol_sha256=sha(out / 'protocol.json'),
                final_test_read=False, v24_read=False, base_weights_trained=False,
                artifacts={'value.json': sha(out / 'value.json')}))
            verify_output(out)
            self.rt.write_json(out / 'value.json', dict(x=2))
            with self.assertRaises(RuntimeError):
                verify_output(out)

    def test_exact_epoch_resume_with_optimizer_scheduler_dropout(self):
        torch.manual_seed(2027)
        initial_model, initial_head = ToyBackbone(), nn.Linear(4, 3)
        args = SimpleNamespace(device='cpu', teacher_batch=8, teacher_epochs=3, workers=0, teacher_job=1, teacher_jobs=2)
        identity = dict(test='synthetic', classes=['A', 'B', 'C'])
        class Progress:
            def update(self, *a, **k):
                pass
            @contextlib.contextmanager
            def heartbeat(self, *a, **k):
                yield
        class Interrupt(Progress):
            def update(self, stage, **k):
                if stage == 'stageA_epoch_saved' and k['epoch'] == 1:
                    raise KeyboardInterrupt('test-only saved epoch interruption')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, val = StaticDataset(48), StaticDataset(12)
            a = train_teacher(self.rt, copy.deepcopy(initial_model), copy.deepcopy(initial_head), data, val,
                torch.ones(3), 3, 2027, 8, root / 'full', identity, args, Progress())
            with self.assertRaises(KeyboardInterrupt):
                train_teacher(self.rt, copy.deepcopy(initial_model), copy.deepcopy(initial_head), data, val,
                    torch.ones(3), 3, 2027, 8, root / 'resume', identity, args, Interrupt())
            b = train_teacher(self.rt, copy.deepcopy(initial_model), copy.deepcopy(initial_head), data, val,
                torch.ones(3), 3, 2027, 8, root / 'resume', identity, args, Progress())
            for key in ('backbone_trainable', 'teacher_head'):
                for name in a[key]:
                    self.assertTrue(torch.equal(a[key][name], b[key][name]))
            self.assertEqual(a['selected_epoch'], b['selected_epoch'])
            self.assertEqual([r['validation'] for r in a['history']], [r['validation'] for r in b['history']])


if __name__ == '__main__':
    unittest.main()
