"""Pinned seed2027 development inputs for the first P1 loss ablation."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'supplements/equal_closure_v1'))
from closure_inputs import (ClosureInputs, load_development, PARENT, HEAD_SEED,
                            TEACHER_SEED, tensor_digest)
from common import read_json, digest, sha
from run_xmix import safe_child, verify_artifacts

CLOSURE = PROJECT / 'results/equal_closure_dev_v1/a7c6def472e6bf7e'
FOLDS = ('fold1', 'fold2', 'fold3')
ROLES = ('dev_threshold', 'dev_id', 'dev_ood')
EXPECTED_HOLDOUTS = [['Barite', 'Molybdenite'], ['Dolomite', 'Vesuvianite'],
                     ['Apatite', 'Zircon']]


class LossInputs(ClosureInputs):
    def __init__(self):
        super().__init__()
        self.closure_protocol = read_json(CLOSURE / 'protocol.json')
        self.closure_complete = read_json(CLOSURE / 'COMPLETE.json')
        p, c = self.closure_protocol, self.closure_complete
        if (digest(p)[:16] != CLOSURE.name or p['smoke']
                or p['teacher_seed'] != TEACHER_SEED or p['head_seed'] != HEAD_SEED
                or p['epochs'] != 25 or p['batch_size'] != 256
                or p['holdouts'] != EXPECTED_HOLDOUTS or self.heldouts != EXPECTED_HOLDOUTS
                or c['status'] != 'development_closure_complete'
                or c['final_test_read'] or len(self.classes) != 36):
            raise RuntimeError('Expected complete pinned seed2027 development closure')
        verify_artifacts(CLOSURE, c)
        for rel, expected in {**p['ancestor_sources'], **p['sources']}.items():
            if sha(safe_child(PROJECT, rel)) != expected:
                raise RuntimeError('Closure ancestor source changed: ' + rel)
            self.locked_sources[rel] = expected
        for fold in FOLDS:
            for arm in ('last_uniform', 'equal_uniform', 'equal_sum'):
                home = (PARENT / fold / f'headseed{HEAD_SEED}' / arm
                        if arm != 'equal_sum' else CLOSURE / fold / arm)
                for filename in ('dev_scores.npz', 'dev_scores.sha256', 'latest.pt',
                                 'latest.sha256', 'history.json', 'metrics.json'):
                    if not (home / filename).is_file():
                        raise RuntimeError('Missing pinned replay input: ' + str(home / filename))
        for name in ('protocol.json', 'COMPLETE.json'):
            self.origin_hashes[str(CLOSURE / name)] = sha(CLOSURE / name)

    def verify_unchanged(self):
        super().verify_unchanged()
        verify_artifacts(CLOSURE, self.closure_complete)
