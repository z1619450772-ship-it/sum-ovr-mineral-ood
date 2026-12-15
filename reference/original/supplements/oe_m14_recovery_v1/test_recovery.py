"""Regression tests for the exact full-history checkpoint failure; synthetic only."""
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import recover
from mineral_ftof.models import LinearHead


class RecoveryTests(unittest.TestCase):
    def test_actual_fit_full_history_safe_roundtrip(self):
        rng = np.random.default_rng(2026)
        train = {'features': rng.normal(size=(12, 4)).astype(np.float32), 'labels': np.arange(12)%3}
        aux = {'features': rng.normal(size=(8, 4)).astype(np.float32)}
        state, history = recover.oe.fit_head(LinearHead(4,3).state_dict(), train, aux, np.arange(8)%2,
            seed=17, weight=.5, device='cpu', epochs=2, batch=5)
        # Preserve the exact original history bug here to prevent a false-positive test.
        self.assertIsInstance(history[-1]['weighted_aux_loss'], np.floating)
        package = {'state': state, 'history': history, 'token':'synthetic', 'seed':17}
        clean = recover.native_metadata(package)
        restored = recover.safe_roundtrip(clean)
        self.assertIs(type(restored['history'][-1]['weighted_aux_loss']), float)
        self.assertEqual(restored['history'], history)
        self.assertEqual(recover.state_digest(state), recover.state_digest(restored['state']))

    def test_restricted_loader_and_parameters_unchanged(self):
        package = {'state':LinearHead(4,3).state_dict(), 'history':[{'weighted_aux_loss':np.float64(.73)}]}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'old.pt'
            recover.common.save_torch(p, package)
            before = recover.common.sha(p)
            with self.assertRaises(Exception):
                torch.load(p, weights_only=True, map_location='cpu')
            allowed_before = list(torch.serialization.get_safe_globals())
            clean = recover.read_legacy_checkpoint(p, before)
            self.assertSetEqual(set(allowed_before), set(torch.serialization.get_safe_globals()))
            self.assertEqual(recover.common.sha(p), before)
            self.assertEqual(recover.state_digest(package['state']), recover.state_digest(clean['state']))
            self.assertIs(type(clean['history'][0]['weighted_aux_loss']), float)

    def test_checksum_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'old.pt'
            recover.common.save_torch(p, {'state':LinearHead(4,3).state_dict()})
            with self.assertRaises(RuntimeError):
                recover.read_legacy_checkpoint(p, '0'*64)

    def test_unexpected_numpy_array_payload_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'not_a_supported_head.pt'
            recover.common.save_torch(p, {'state':LinearHead(4,3).state_dict(), 'bad':np.arange(3)})
            with self.assertRaises(RuntimeError):
                recover.read_legacy_checkpoint(p, recover.common.sha(p))

    def test_nonfinite_and_unknown_metadata_rejected(self):
        for value in (float('nan'), float('inf'), np.float64('nan'), object(), complex(1,2)):
            with self.assertRaises(TypeError):
                recover.native_metadata({'bad':value})

    def test_migration_reuses_parameters_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            source, out = Path(td)/'source', Path(td)/'recovered'
            (source/'seed3407').mkdir(parents=True)
            (source/'m14').mkdir()
            out.mkdir()
            relative = 'seed3407/oe_050.pt'
            head = {'state':LinearHead(768,36).state_dict(), 'history':[{'weighted_aux_loss':.3}],
                    'token':'old', 'seed':3407, 'name':'oe_050', 'weight':.5}
            recover.common.save_torch(source/relative, head)
            recover.common.save_npz(source/'m14/m14_dev.npz', {'support':np.zeros((2,64))})
            inventory = {'source_root':str(source),'source_token':'old','artifacts':{
                relative:recover.common.sha(source/relative),
                'm14/m14_dev.npz':recover.common.sha(source/'m14/m14_dev.npz')}}
            before = {n:recover.common.sha(source/n) for n in inventory['artifacts']}
            a = recover.migrate_models(out, 'new', inventory, {relative:head})
            b = recover.migrate_models(out, 'new', inventory, {relative:head})
            self.assertEqual(a,b)
            self.assertEqual(before,{n:recover.common.sha(source/n) for n in inventory['artifacts']})
            result = recover.common.load_torch(out/relative)
            self.assertEqual(result['token'],'new')
            self.assertEqual(result['inherited_from_token'],'old')
            self.assertEqual(recover.state_digest(result['state']), recover.state_digest(head['state']))

    def test_head_validation_rejects_incomplete_training(self):
        value = {'state':LinearHead(768,36).state_dict(), 'token':'old', 'seed':3407,
                 'name':'oe_050','weight':.5,'steps':8875,
                 'history':[{'epoch':i+1,'steps':355} for i in range(25)]}
        recover.validate_head(value,3407,'oe_050',.5,'old')
        value['history'].pop()
        with self.assertRaises(RuntimeError):
            recover.validate_head(value,3407,'oe_050',.5,'old')

    def test_orchestrator_has_no_training_calls(self):
        import ast
        tree = ast.parse(Path(recover.__file__).read_text())
        forbidden = {'train_seed','train_domain','fit_head','fit_model','train_ovr_head','fit'}
        calls = {n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id
                 for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,(ast.Name,ast.Attribute))}
        self.assertFalse(calls & forbidden)


if __name__ == '__main__':
    unittest.main()
