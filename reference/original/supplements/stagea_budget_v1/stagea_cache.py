"""Compact, checked last/equal features for NEW budget-specific Teachers."""
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from stagea_spec import ROLES, SHARD, read_json
from stagea_train import CheckedImages


def selected_rows(inputs, expected, smoke):
    rows = inputs.by_seed[2027].base.rows
    if not smoke:
        return rows, expected
    from inputs import smoke_indices
    selected, hashes = {}, {}
    fit = inputs.by_seed[2027].base.cal_fit
    for role in ROLES:
        names = np.array([r['label'] for r in rows[role]])
        if role == 'calibration_id':
            ix = np.sort(np.concatenate([np.flatnonzero(fit == b)[smoke_indices(names[fit == b], 2)] for b in (False, True)]))
        else:
            ix = smoke_indices(names, 2 if role == 'train_id' else 4)
        selected[role] = [rows[role][int(i)] for i in ix]; hashes[role] = expected[role][ix]
    return selected, hashes


def validate_shard(q, rows, hashes):
    from common import row_arrays
    for key, value in row_arrays(rows).items():
        if not np.array_equal(q[key], value):
            raise RuntimeError('New budget cache row mismatch: ' + key)
    if not np.array_equal(q['image_sha256'], hashes):
        raise RuntimeError('Budget cache image identity mismatch')
    for key in ('last', 'equal'):
        if q[key].shape != (len(rows), 768) or q[key].dtype != np.float32 or not np.isfinite(q[key]).all():
            raise RuntimeError('Invalid compact budget feature matrix')


def extraction_batches(length, pending_starts, batch_size):
    """One worker pool per role; batches never cross a 512-row shard boundary."""
    if length < 1 or batch_size < 1 or list(pending_starts) != sorted(set(pending_starts)):
        raise ValueError('Invalid extraction batch plan')
    indices, batches = [], []
    for start in pending_starts:
        if start < 0 or start >= length or start % SHARD:
            raise ValueError('Invalid pending shard')
        n = min(SHARD, length - start)
        offset = len(indices); indices.extend(range(start, start + n))
        batches.extend(list(range(offset + s, offset + min(s + batch_size, n)))
                       for s in range(0, n, batch_size))
    return np.asarray(indices, dtype=np.int64), batches


def extract(rt, model, transform, rows_by_role, hashes, root, identity, args, progress):
    from common import load_npz, row_arrays
    from xmix_method import LayerCapture, mix
    root = Path(root)
    model.eval()
    parents, views, banks = {}, {}, {}
    capture = LayerCapture(model)
    total = sum(len(v) for v in rows_by_role.values()); done = 0
    try:
        for role in ROLES:
            rr = rows_by_role[role]; pieces = []
            pending = [s for s in range(0, len(rr), SHARD)
                       if not (root / role / f'{s:07d}.npz').exists()]
            ix, batch_plan = extraction_batches(len(rr), pending, args.extract_batch)
            iterator = dl = None
            if len(ix):
                # Start workers once per role, not once per shard (hundreds of spawns).
                ds = CheckedImages([rr[int(i)] for i in ix], transform, hashes[role][ix], ROLES)
                dl = DataLoader(ds, batch_sampler=batch_plan, num_workers=args.workers,
                    pin_memory=args.device == 'cuda',
                    multiprocessing_context='spawn' if args.workers else None)
                iterator = iter(dl)
            for start in range(0, len(rr), SHARD):
                rows = rr[start:start + SHARD]; hh = hashes[role][start:start + len(rows)]
                path = root / role / f'{start:07d}.npz'
                desc = dict(identity=identity, role=role, start=start, stop=start + len(rows),
                    rows_sha256=rt.digest(rows), dtype='float32', saved_features=('last', 'equal'))
                # JSON serializes tuples as lists; use an explicitly JSON-native identity.
                desc['saved_features'] = ['last', 'equal']
                if path.exists():
                    if read_json(path.with_suffix('.json')) != desc:
                        raise RuntimeError('Budget extraction resume identity changed')
                    q = load_npz(path)
                else:
                    last, equal, consumed = [], [], 0
                    while consumed < len(rows):
                        images, _, _, paths = next(iterator)
                        expected_paths = [r['relative_path'] for r in rows[consumed:consumed + len(images)]]
                        if list(paths) != expected_paths:
                            raise RuntimeError('Pending feature batches changed image order')
                        final, unit, norm = capture(images.to(args.device, non_blocking=True))
                        f, u, n = final.cpu().numpy(), unit.cpu().numpy(), norm.cpu().numpy()
                        last.append(f.astype(np.float32)); equal.append(mix(u, np.ones(12) / 12, n))
                        consumed += len(images)
                    q = dict(**row_arrays(rows), image_sha256=np.asarray(hh),
                        last=np.concatenate(last), equal=np.concatenate(equal))
                    rt.freeze_json(path.with_suffix('.json'), desc); rt.save_npz(path, q)
                validate_shard(q, rows, hh); pieces.append(q); done += len(rows)
                progress.update('extract_budget_compact_features', **identity,
                    role=role, done=done, total=total, percent=round(100 * done / total, 2),
                    no_dense_12layer_cache=True)
            parents[role] = {key: np.concatenate([q[key] for q in pieces])
                             for key in ('labels', 'names', 'paths')}
            parents[role]['features'] = np.concatenate([q['last'] for q in pieces])
            views[role] = np.concatenate([q['equal'] for q in pieces])
            pp, hh = parents[role]['paths'], np.concatenate([q['image_sha256'] for q in pieces])
            banks[role] = dict(paths=pp, image_sha256=hh, lookup={str(p): i for i, p in enumerate(pp)})
            if iterator is not None:
                try:
                    next(iterator)
                    raise RuntimeError('Extra pending extraction batch')
                except StopIteration:
                    pass
                del iterator, dl, ds
            del pieces
        return parents, views, banks
    finally:
        capture.close()
