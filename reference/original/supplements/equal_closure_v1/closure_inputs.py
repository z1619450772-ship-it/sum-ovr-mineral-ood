"""Read-only, pinned seed2027 DEVELOPMENT caches; no extraction or test access."""
from pathlib import Path
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'supplements/equal_backbone_v1'))
from seed_inputs import SeedInputs, ALLOWED, TEACHER_SEED, HEAD_SEED, tensor_digest
from compact_cache import validate_shard, select_indices
from common import read_json, sha, digest, load_npz, row_arrays
from run_xmix import verify_artifacts, safe_child

PARENT = PROJECT/'results/equal_backbone_dev_v1/654ca95a3c45e567'


class ClosureInputs(SeedInputs):
    def __init__(self):
        super().__init__()
        self.parent_protocol = read_json(PARENT/'protocol.json')
        self.parent_complete = read_json(PARENT/'COMPLETE.json')
        p, c = self.parent_protocol, self.parent_complete
        if (digest(p)[:16] != PARENT.name or p['smoke'] or p['teacher_seed'] != TEACHER_SEED
                or p['head_seed'] != HEAD_SEED or p['epochs'] != 25
                or c['status'] != 'independent_seed_dev_complete' or c['final_test_read']):
            raise RuntimeError('Expected pinned complete independent-seed DEVELOPMENT parent')
        verify_artifacts(PARENT, c)
        for rel, expected in {**p['locked_ancestor_sources'], **p['sources']}.items():
            if sha(safe_child(PROJECT, rel)) != expected:
                raise RuntimeError('Parent source changed: '+rel)
            self.locked_sources[rel] = expected
        for name in ('protocol.json', 'COMPLETE.json'):
            self.origin_hashes[str(PARENT/name)] = sha(PARENT/name)
        if p['seed_audit'] != self.seed_audit or p['holdouts'] != self.heldouts:
            raise RuntimeError('Parent seed/holdout identity changed')

    def verify_unchanged(self):
        super().verify_unchanged()
        verify_artifacts(PARENT, self.parent_complete)


def load_development(inputs, smoke, progress):
    """Reuse only already-complete shards. Never writes caches or reads images."""
    selected = select_indices(inputs, smoke)
    old_hashes = inputs.old_image_hashes()
    parents, views, banks, audits = {}, {}, {}, {}
    for role in ALLOWED:
        rr = inputs.base.rows[role]
        original = inputs.base.cache(role) if role != 'calibration_id' else None
        equal, last, paths, hashes = [], [], [], []
        max_norm_relative_error = 0.
        for start in range(0, len(rr), 512):
            rows = rr[start:start+512]
            path = PARENT/'cache'/role/f'{start:07d}.npz'
            d = read_json(path.with_suffix('.json'))
            if (d['run_hash'] != digest(inputs.parent_protocol) or d['teacher_seed'] != TEACHER_SEED
                    or d['role'] != role or d['rows_sha256'] != digest(rows)
                    or d['start'] != start or d['stop'] != start+len(rows)):
                raise RuntimeError('Compact cache provenance mismatch')
            q = load_npz(path)
            validate_shard(q, rows, old_hashes[role][start:start+len(rows)], role)
            f = q['last'] if original is None else original['features'][start:start+len(rows)]
            ei = q['evidence_indices']
            if len(ei):
                # Existing train cache and later forward differ slightly in FP32.
                rel = np.abs(np.linalg.norm(f[ei], axis=1)-q['norm'])/q['norm']
                max_norm_relative_error = max(max_norm_relative_error, float(rel.max()))
            equal.append(q['equal']); last.append(f); paths.extend(q['paths']); hashes.extend(q['image_sha256'])
        if max_norm_relative_error > 1e-4:
            raise RuntimeError('Cached last norm inconsistent with saved layer evidence')
        ix = selected[role]
        rows = [rr[int(i)] for i in ix]
        parents[role] = {**row_arrays(rows), 'features':np.concatenate(last)[ix]}
        views[role] = np.concatenate(equal)[ix]
        pp, hh = np.asarray(paths)[ix], np.asarray(hashes)[ix]
        banks[role] = dict(paths=pp, image_sha256=hh, lookup={str(p):i for i,p in enumerate(pp)})
        audits[role] = dict(rows=len(ix), sparse_norm_max_relative_error=max_norm_relative_error,
            source=str(PARENT/'cache'/role), no_image_io=True)
        progress.update('reuse_compact_cache', role=role, rows=len(ix), no_new_features=True)
        del original, last, equal
    return parents, views, banks, audits
