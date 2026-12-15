"""Development only: dense features, with a common frozen backbone per seed."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from common import load_npz, read_json, write_json, digest
from second_inputs import MIX_PARENT
from xmix_cache import ALLOWED, extract_banks, SHARD, locate
from xmix_method import mix, layer_weights

EQUAL = np.full(12, 1 / 12)
ARMS = ('equal12', 'last9', 'variance', 'learned')


def read_3407(inp, parents, progress):
    result = {}
    for role in ALLOWED:
        paths = parents[role]['paths']
        index = {r['relative_path']: i for i, r in enumerate(inp.base.rows[role])}
        ix = np.asarray([index[str(p)] for p in paths])
        u = np.empty((len(ix), 12, 768), np.float32)
        norm = np.empty(len(ix), np.float32)
        for start in np.unique(ix // SHARD * SHARD):
            q = load_npz(MIX_PARENT / 'cache' / role / f'{start:07d}.npz')
            dst = np.flatnonzero((ix >= start) & (ix < start + SHARD))
            src = ix[dst] - start
            if not np.array_equal(paths[dst], q['paths'][src]):
                raise RuntimeError('3407 layer path mismatch')
            u[dst], norm[dst] = q['unit'][src], q['norm'][src]
        result[role] = dict(unit=u, norm=norm, paths=paths)
        progress.update('dense_3407_ready', role=role, rows=len(paths))
    return result


def read_2027(inp, parents, banks, folder, args, progress):
    # Work in the selected row order even in the small smoke run.
    rows, selected = {}, {}
    for role in ALLOWED:
        index = {r['relative_path']: r for r in inp.base.rows[role]}
        rows[role] = [index[str(p)] for p in parents[role]['paths']]
        selected[role] = np.arange(len(rows[role]))
        for row in rows[role]:
            path = Path(row['relative_path'])
            prefix = 'Train_OOD' if role == 'train_aux' else 'ID'
            if row['role'] != role or path.is_absolute() or '..' in path.parts or path.parts[0] != prefix:
                raise RuntimeError('Image outside development pool')
    subset = SimpleNamespace(base=SimpleNamespace(rows=rows, ck=inp.base.ck))
    token = digest(dict(seed=2027, extract_batch=args.extract_batch, backbone=args.backbone,
                        sources=inp.origin_hashes, roles={r: digest(rows[r]) for r in ALLOWED}))
    folder = folder / token[:16]
    folder.mkdir(parents=True, exist_ok=True)
    dense = extract_banks(subset, parents, selected, folder, token, args, progress)
    for role in ALLOWED:
        hashes = banks[role]['image_sha256']
        for start in range(0, len(hashes), SHARD):
            file = folder / 'cache' / role / f'{start:07d}.npz'
            with np.load(file, allow_pickle=False) as q:
                if not np.array_equal(q['image_sha256'], hashes[start:start+SHARD]):
                    raise RuntimeError(f'Image bytes differ from original: {role} {start}')
    return dense


def prepare_dense(inputs, seed, parents, banks, views, folder, args, progress):
    if set(parents) != set(ALLOWED) or set(banks) != set(ALLOWED):
        raise RuntimeError('Unexpected feature role')
    inp = inputs.by_seed[seed]
    dense = (read_3407(inp, parents, progress) if seed == 3407 else
             read_2027(inp, parents, banks, folder, args, progress))
    checks = {}
    for role, bank in dense.items():
        bank['lookup'] = banks[role]['lookup']
        ref = views[role]
        replay = mix(bank['unit'], EQUAL, bank['norm'])
        error = float(np.max(np.linalg.norm(ref-replay, axis=1) /
                             np.maximum(np.linalg.norm(ref, axis=1), 1e-8)))
        if not np.isfinite(error) or error > .005:
            raise RuntimeError(f'Equal replay discrepancy: {role} {error}')
        checks[role] = dict(n=len(ref), max_relative_l2=error)
        print(f'[CACHE] {seed} {role} n={len(ref)} max relative L2={error:.6g}')
    # The statistic is fitted only on Train-ID, never on the auxiliary pool.
    alpha, _ = layer_weights(dense['train_id']['unit'])
    weights = dict(equal12=EQUAL, last9=np.r_[np.zeros(3),np.full(9,1/9)], variance=alpha)
    checks['variance_weights'] = alpha.tolist()
    write_json(folder / 'layers.json', checks)
    for bank in dense.values():
        bank['raw'] = (torch.as_tensor(bank.pop('unit'), device=args.device),
                       torch.as_tensor(bank.pop('norm'), device=args.device))
        bank['fixed'] = {}
        for method, w in weights.items():
            bank['fixed'][method] = torch.cat([
                fuse((u, n), torch.as_tensor(w, device=args.device))
                for u,n in zip(*(x.split(512) for x in bank['raw']))])
    return dense, weights


def fuse(features, alpha):
    # Same formula for all arms. FP64 accumulation, FP32 input to the OvR head.
    u, n = features
    return ((u * alpha.double()[None, :, None]).sum(1) * n[:, None]).float()


def mapped(dense, array):
    role, idx = locate(dense, array)
    bank = dense[role]
    return bank, torch.as_tensor(idx, device=bank['raw'][0].device)


def feature(source, method, index, alpha=None):
    bank, rows = source
    selected = rows[index]
    if method == 'learned':
        return fuse(tuple(x.index_select(0, selected) for x in bank['raw']), alpha)
    return bank['fixed'][method].index_select(0, selected)
