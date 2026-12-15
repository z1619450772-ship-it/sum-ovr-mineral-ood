"""Tiny synthetic end-to-end check of freeze -> scoring -> metrics -> summaries."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mineral_ftof.models import LinearHead
from mineral_ftof.calibration import id_threshold
import common
import oe
import domain
import run as runner
from test_supplement import SilentProgress


class PipelineTest(unittest.TestCase):
    def test_synthetic_complete_pipeline_and_replay(self):
        rng = np.random.default_rng(15)
        classes = ['A', 'B', 'C']
        rows, data = {}, {}
        for role, n in [('threshold_id', 45), ('test_id', 30), ('ood_v23', 20), ('ood_v24', 18)]:
            ood = role.startswith('ood')
            rows[role] = [{'label_idx': -1 if ood else i%3,
                           'label': ('X' if i%2 else 'Y') if ood else classes[i%3],
                           'relative_path': f'{role}/{i}.jpg', 'source_group': f'g{i//2}'} for i in range(n)]
            data[role] = {**common.row_arrays(rows[role]), 'features': rng.normal(size=(n, 4)).astype(np.float32)}
        state = LinearHead(4, 3).state_dict()
        token = 'synthetic-only-not-an-experiment'
        progress = SilentProgress()
        with tempfile.TemporaryDirectory(prefix='oe_m14_test_') as td:
            root = Path(td)/'new'
            parent = Path(td)/'parent'
            root.mkdir()
            (root/'m14').mkdir()
            common.write_json(root/'protocol.json', {'token': token})
            inputs = SimpleNamespace(classes=classes, rows=rows, train_counts={c: 100 for c in classes},
                checkpoints={s: {'teacher_head': state} for s in common.SEEDS}, input_hashes={})
            accesses = []

            def cache(seed, role, frozen=None):
                if role in common.TEST_ROLES:
                    common.require_frozen(frozen)
                    accesses.append(role)
                return {k: v.copy() for k, v in data[role].items()}

            inputs.cache = cache
            with patch.object(oe, 'PARENT', parent), patch.object(runner, 'PARENT', parent):
                for seed in common.SEEDS:
                    home, out = parent/f'seed{seed}', root/f'seed{seed}'
                    home.mkdir(parents=True)
                    out.mkdir()
                    for name in ('sum_ovr', 'hard_020'):
                        common.save_torch(home/f'head_{name}.pt', {'state': state})
                        inputs.input_hashes[str(home/f'head_{name}.pt')] = common.sha(home/f'head_{name}.pt')
                    for name, weight in common.HEADS:
                        # Different deterministic heads exercise native versus fixed prediction plumbing.
                        altered = {k: v.clone() for k, v in state.items()}
                        altered['linear.bias'] += torch.tensor([weight, -weight, 0.])
                        common.save_torch(out/f'{name}.pt', {'state': altered, 'token': token})
                    _, raw = oe.score_role(inputs, root, seed, 'threshold_id', 'cpu')
                    cuts = {n: id_threshold(raw[n], .95) for n in ('energy','sum_ovr','hard_020')}
                    common.write_json(home/'thresholds_before_test.json', {'thresholds': cuts})
                    oe.threshold_seed(inputs, root, token, seed, 'cpu', progress)
                self.assertFalse(accesses)

                train = rng.normal(size=(40, 4))
                for name in ('m14_formula', 'm14_dev'):
                    model, _ = domain.fit_model(train, .1, .25, name=='m14_dev', progress, 'test')
                    common.save_npz(root/'m14'/f'{name}.npz', model)
                common.write_json(root/'m14/selection.json', {'token': token})

                class FakeExtractor:
                    def get(self, role, rr, frozen=None):
                        if role in common.TEST_ROLES:
                            common.require_frozen(frozen)
                        d = {k: v.copy() for k, v in data[role].items()}
                        d['logits'] = d['features'][:, :3]
                        return d

                extractor = FakeExtractor()
                domain.threshold_domain(inputs, root, token, extractor, progress)
                with self.assertRaises(RuntimeError):
                    runner.evaluate_seed(inputs, root, token, 3407, 'cpu', progress, root/'missing.json', 100)
                gate = runner.lock_all(root, token)

                # Build synthetic reference outputs solely to verify saved-reference replay plumbing.
                for seed in common.SEEDS:
                    aa, vv = {}, {}
                    for role in common.ROLES:
                        aa[role], vv[role] = oe.score_role(inputs, root, seed, role, 'cpu', gate)
                    cuts = common.read_json(parent/f'seed{seed}/thresholds_before_test.json')['thresholds']
                    metrics = {}
                    for version in ('v23','v24'):
                        metrics[version] = {n: runner.metric_pack(
                            {r: vv[r][n] for r in common.ROLES},
                            {r: vv[r]['teacher_prediction'] for r in common.ROLES}, aa, inputs, cuts[n], 'ood_'+version)
                            for n in cuts}
                    common.write_json(parent/f'seed{seed}/metrics.json', {'metrics': metrics})
                    common.write_json(parent/f'seed{seed}/COMPLETE.json',
                        {'metrics_sha256': common.sha(parent/f'seed{seed}/metrics.json')})
                    runner.evaluate_seed(inputs, root, token, seed, 'cpu', progress, gate, 100)
                    result = common.read_json(root/f'seed{seed}/metrics.json')
                    self.assertEqual(result['original_replay_max_error'], 0.)
                    self.assertEqual(len(result['metrics']['v23']), 19)
                    self.assertTrue(runner.result_complete(root/f'seed{seed}', token))
                    # Completed-stage reuse must not call the input cache again.
                    previous = len(accesses)
                    runner.evaluate_seed(inputs, root, token, seed, 'cpu', progress, gate, 100)
                    self.assertEqual(len(accesses), previous)
                runner.evaluate_domain(inputs, root, token, extractor, progress, gate)
                runner.summarize(root, token)
                self.assertTrue((root/'comparison_summary.csv').is_file())
                self.assertTrue((root/'per_ood_class.csv').is_file())
                self.assertIn('回顾性', (root/'REPORT.md').read_text())
                domain_results = common.read_json(root/'m14/metrics.json')['metrics']['v23']
                self.assertEqual(len(domain_results), 6)
                common.write_json(root/'m14/metrics.json', {'tampered': True})
                with self.assertRaises(RuntimeError):
                    runner.result_complete(root/'m14', token)


if __name__ == '__main__':
    unittest.main()
