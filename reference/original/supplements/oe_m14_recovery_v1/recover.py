#!/usr/bin/env python
"""Recover the completed OE/M14 models, then evaluate. Never calls a trainer/fit."""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LEGACY = PROJECT / 'supplements/oe_m14_v2'
sys.path.insert(0, str(LEGACY))
import common
import oe
import domain
import run as evaluation


def native_metadata(value):
    """Only tensors and ordinary safe metadata; reject unexpected Python objects."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.generic):
        return native_metadata(value.item())
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise TypeError('Checkpoint metadata keys must be strings')
        return {k: native_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        values = [native_metadata(v) for v in value]
        return tuple(values) if isinstance(value, tuple) else values
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise TypeError(f'Unsupported or non-finite checkpoint metadata: {type(value).__name__}')


def state_digest(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        a = tensor.detach().cpu().contiguous()
        h.update(f'{name}:{a.dtype}:{tuple(a.shape)}\0'.encode())
        h.update(a.numpy().tobytes())
    return h.hexdigest()


def safe_roundtrip(value):
    """Check the exact full checkpoint with the default restricted loader."""
    stream = io.BytesIO()
    torch.save(value, stream)
    stream.seek(0)
    restored = torch.load(stream, map_location='cpu', weights_only=True)
    if 'state' in value and state_digest(restored['state']) != state_digest(value['state']):
        raise RuntimeError('Tensor parameters changed during safe roundtrip')
    return restored


def read_legacy_checkpoint(path, expected):
    common.verify_sha(path, expected)
    symbols = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    allowed_names = {'numpy.dtype', 'numpy.core.multiarray.scalar', 'numpy._core.multiarray.scalar'}
    if symbols - allowed_names:
        raise RuntimeError(f'Unexpected globals in source checkpoint: {symbols - allowed_names}')
    # These standard numeric constructors are allowed ONLY for this checksum-verified file.
    # Never use weights_only=False and never install a persistent global allow-list.
    scalar = np.core.multiarray.scalar
    allowed = [np.dtype, type(np.dtype(np.float64)),
               (scalar, 'numpy.core.multiarray.scalar'), (scalar, 'numpy._core.multiarray.scalar')]
    with torch.serialization.safe_globals(allowed):
        old = torch.load(path, map_location='cpu', weights_only=True)
    cleaned = native_metadata(old)
    clean = safe_roundtrip(cleaned)
    if state_digest(clean['state']) != state_digest(old['state']):
        raise RuntimeError('Normalization changed parameters')
    return clean


def validate_head(value, seed, name, weight, source_token):
    if any(value.get(k) != v for k, v in {'seed': seed, 'name': name, 'weight': weight,
                                        'token': source_token, 'steps': 8875}.items()):
        raise RuntimeError('Source head provenance mismatch')
    history = value['history']
    if len(history) != 25 or [r['epoch'] for r in history] != list(range(1, 26)) or sum(r['steps'] for r in history) != 8875:
        raise RuntimeError('Source head training is incomplete')
    state = value['state']
    if set(state) != {'linear.weight', 'linear.bias'} or state['linear.weight'].shape != (36, 768) or state['linear.bias'].shape != (36,):
        raise RuntimeError('Source head dimensions mismatch')
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()):
        raise RuntimeError('Invalid source head parameters')


def preflight():
    inventory = common.read_json(HERE / 'SOURCE_INVENTORY.json')
    source = Path(inventory['source_root'])
    original = common.read_json(source / 'protocol.json')
    if common.digest(original) != inventory['source_token'] or source.name != inventory['source_token'][:16]:
        raise RuntimeError('Source protocol identity changed')
    for filename, expected in inventory['artifacts'].items():
        if Path(filename).is_absolute() or '..' in Path(filename).parts or common.sha(source / filename) != expected:
            raise RuntimeError(f'Source artifact changed: {filename}')
    for filename, expected in {**original['source_hashes'], **original['locked_parent_sources']}.items():
        if common.sha(PROJECT / filename) != expected:
            raise RuntimeError(f'Locked implementation changed: {filename}')
    # This recovery is explicitly scoped to the failure before threshold/test freeze.
    if any((source / n).exists() for n in ('FROZEN_BEFORE_TEST.json', 'TEST_ACCESS_RECORD.json', 'COMPLETE.json')):
        raise RuntimeError('Source has progressed beyond the audited failure; refusing ambiguous recovery')
    torch.set_num_threads(original['threads'])
    inputs = common.Inputs()
    args = SimpleNamespace(batch_size=original['batch_size'], workers=original['workers'], bootstrap=original['bootstrap'])
    if evaluation.make_protocol(inputs, args) != original:
        raise RuntimeError('Input/runtime/settings differ from the original locked experiment')
    heads = {}
    for seed in common.SEEDS:
        for name, weight in common.HEADS:
            relative = f'seed{seed}/{name}.pt'
            head = read_legacy_checkpoint(source / relative, inventory['artifacts'][relative])
            validate_head(head, seed, name, weight, inventory['source_token'])
            if head['history'] != common.read_json(source / f'seed{seed}/{name}_history.json'):
                raise RuntimeError('Saved training history disagrees with checkpoint')
            heads[relative] = head
            print(f'CHECK HEAD seed={seed} name={name}: 25 epochs / 8875 steps, safe full-checkpoint roundtrip OK', flush=True)
    selection = common.read_json(source / 'm14/selection.json')
    if selection['token'] != inventory['source_token'] or len(selection['records']) != 12:
        raise RuntimeError('Source domain selection mismatch')
    for name in ('m14_formula', 'm14_dev'):
        relative = f'm14/{name}.npz'
        model = common.load_npz(source / relative, inventory['artifacts'][relative])
        meta = json.loads(str(model['metadata']))
        if meta['token'] != inventory['source_token'] or meta['name'] != name or meta['fit_n'] != 17753 or meta['fit_status'] != 0:
            raise RuntimeError('Domain model provenance mismatch')
        if model['support'].shape[1] != 64 or any(not np.isfinite(v).all() for k, v in model.items() if k != 'metadata'):
            raise RuntimeError('Invalid inherited OCSVM parameters')
    return inputs, inventory, original, heads


def make_recovery_protocol(original, inventory):
    value = deepcopy(original)
    value['version'] = 'oe-m14-evaluation-recovery-v1'
    value['recovery'] = {
        'source_run': inventory['source_root'], 'source_protocol_token': inventory['source_token'],
        'source_inventory_sha256': common.sha(HERE / 'SOURCE_INVENTORY.json'),
        'source_artifacts': inventory['artifacts'],
        'changes': 'NumPy numeric metadata -> Python scalars; trained parameter tensors unchanged',
        'retraining': False, 'ocsvm_refitting': False, 'hyperparameter_selection': False,
        'implementation': {str(p.relative_to(PROJECT)): common.sha(p) for p in sorted(HERE.glob('*.py'))},
        'launcher_sha256': common.sha(PROJECT / 'scripts/resume_oe_m14_evaluation.sh'),
        'note': 'Original source files/protocols/results are immutable. New token records recovery, not new training.'}
    return value


def migrate_models(root, token, inventory, heads):
    """Write normalized copies into a separate run; never overwrite source weights."""
    source = Path(inventory['source_root'])
    audit = {}
    for relative, head in heads.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copied = deepcopy(head)
        copied.update(token=token, inherited_from_token=inventory['source_token'],
                      inherited_checkpoint_sha256=inventory['artifacts'][relative])
        if target.exists():
            restored = common.load_torch(target)
        else:
            common.save_torch(target, copied)
            restored = common.load_torch(target)
        if restored['token'] != token or restored.get('inherited_checkpoint_sha256') != inventory['artifacts'][relative]:
            raise RuntimeError('Migrated head lineage mismatch')
        if state_digest(restored['state']) != state_digest(head['state']) or restored['history'] != head['history']:
            raise RuntimeError('Migrated parameters/history changed')
        hist = target.with_name(target.stem + '_history.json')
        common.freeze_json(hist, restored['history'])
        audit[relative] = {'source_sha256': inventory['artifacts'][relative],
            'migrated_sha256': common.sha(target), 'parameter_sha256': state_digest(restored['state']),
            'parameters_equal': True, 'default_weights_only_load': True}
    for relative, expected in inventory['artifacts'].items():
        if not relative.startswith('m14/'):
            continue
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            tmp = target.with_name(target.name + '.partial')
            shutil.copyfile(source / relative, tmp)
            os.replace(tmp, target)
        if common.sha(target) != expected:
            raise RuntimeError(f'Inherited domain file changed: {relative}')
        if target.suffix == '.npz':
            common.mark_sha(target)
        audit[relative] = {'source_sha256': expected, 'copy_sha256': common.sha(target), 'byte_identical': True}
    common.freeze_json(root / 'RECOVERY_AUDIT.json', {'token': token, 'source_token': inventory['source_token'],
        'no_training_or_refitting': True, 'artifacts': audit})
    return audit


def freeze_recovery(root, token):
    # Same score/threshold freeze semantics, additionally pin the recovery lineage.
    files = [root / 'protocol.json', root / 'RECOVERY_AUDIT.json', root / 'm14/selection.json']
    for seed in common.SEEDS:
        out = root / f'seed{seed}'
        files += [out / 'thresholds.json', out / 'threshold_scores.npz']
        files += [out / f'{name}.pt' for name, _ in common.HEADS]
    files += [root / 'm14' / n for n in ('m14_formula.npz','m14_dev.npz','thresholds.json','threshold_scores.npz')]
    path = root / 'FROZEN_BEFORE_TEST.json'
    common.freeze_json(path, {'state': 'all_models_and_thresholds_frozen', 'token': token,
        'artifacts': {str(p.relative_to(root)): common.sha(p) for p in files}})
    common.require_frozen(path)
    return path


def status():
    pointer = PROJECT / 'results/oe_m14_recovery_v1/LATEST_RUN.json'
    if not pointer.is_file():
        print('恢复评估尚未创建目录；未启动或仍在单测/预检阶段。')
        return
    root = Path(common.read_json(pointer)['root'])
    print('恢复结果目录：', root)
    if (root/'progress.json').is_file():
        print(json.dumps(common.read_json(root/'progress.json'), ensure_ascii=False, indent=2))
    print('全部评估完成：', (root/'COMPLETE.json').is_file())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only', action='store_true', help='Read-only source and full-checkpoint checks; no test arrays')
    p.add_argument('--threshold-only', action='store_true', help='Migrate and fit thresholds; do not evaluate Test roles')
    p.add_argument('--allow-final-test-ood', action='store_true')
    p.add_argument('--status', action='store_true')
    args = p.parse_args()
    if args.status:
        status()
        return
    if not (args.check_only or args.threshold_only or args.allow_final_test_ood):
        p.error('Specify --allow-final-test-ood, --threshold-only or --check-only')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs, inventory, original, heads = preflight()
    protocol = make_recovery_protocol(original, inventory)
    token = common.digest(protocol)
    print(f'RECOVERY_PREFLIGHT_OK protocol={token[:16]} heads=8 svm=2 training=DISABLED fitting=DISABLED', flush=True)
    if args.check_only:
        print('READ-ONLY CHECK complete: no new run directory, no threshold/test evaluation.', flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the fixed ResNet image extraction')
    if shutil.disk_usage(PROJECT).free < 1024**3:
        raise RuntimeError('Less than 1 GiB free disk space')
    base = PROJECT / 'results/oe_m14_recovery_v1'
    base.mkdir(parents=True, exist_ok=True)
    # Share the legacy run lock so old training cannot race the read-only source migration.
    source_base = Path(inventory['source_root']).parent
    with (base/'.run.lock').open('a') as lock, (source_base/'.run.lock').open('a') as old_lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(old_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        root = base / token[:16]
        root.mkdir(exist_ok=True)
        common.freeze_json(root/'protocol.json', protocol)
        common.write_json(base/'LATEST_RUN.json', {'root': str(root), 'token': token, 'pid': os.getpid()})
        progress = common.Progress(root)
        extractor = None
        try:
            if (root/'COMPLETE.json').is_file():
                done = common.read_json(root/'COMPLETE.json')
                common.require_frozen(root/'FROZEN_BEFORE_TEST.json')
                if done['token'] != token or any(common.sha(root/n) != s for n,s in done['artifacts'].items()):
                    raise RuntimeError('Completed recovery integrity failure')
                if not all(evaluation.result_complete(root/folder, token) for folder in ('seed3407','seed2027','m14')):
                    raise RuntimeError('Missing result component')
                progress.update('complete', status='complete', message='Existing complete recovery verified; nothing rerun')
                return
            progress.update('recover_checkpoints', note='No training; parameter identity checks and pure-metadata normalization')
            migrate_models(root, token, inventory, heads)
            for seed in common.SEEDS:
                oe.threshold_seed(inputs, root, token, seed, 'cuda', progress)
            extractor = domain.Extractor(inputs, 'cuda', original['batch_size'], original['workers'], progress, root, token)
            domain.threshold_domain(inputs, root, token, extractor, progress)
            gate = freeze_recovery(root, token)
            progress.update('all_models_and_thresholds_frozen', note='No Test arrays/images accessed by recovery so far')
            if args.threshold_only:
                progress.update('threshold_complete', status='threshold_complete', note='Resume the same script for evaluation')
                return
            common.freeze_json(root/'TEST_ACCESS_RECORD.json', {'token': token,
                'purpose': 'resume original fixed supplemental evaluation after serialization-only repair',
                'freeze_sha256': common.sha(gate), 'source_protocol_token': inventory['source_token'],
                'historical_consumption_locks': 'preserved unchanged'})
            for seed in common.SEEDS:
                evaluation.evaluate_seed(inputs, root, token, seed, 'cuda', progress, gate, original['bootstrap'])
            evaluation.evaluate_domain(inputs, root, token, extractor, progress, gate)
            evaluation.summarize(root, token)
            notes = ('本结果由既有8个已完成的小头及2个已拟合OCSVM恢复评价产生；没有重新训练或选参。\n'
                     '旧checkpoint仅数值元数据转换为Python标量；参数逐元素/摘要一致性见RECOVERY_AUDIT.json。\n'
                     '原失败运行、原始模型与历史协议保留，不用新运行标识伪装新的训练seed或独立盲测。\n')
            (root/'RECOVERY_NOTE.md').write_text(notes, encoding='utf-8')
            for relative, expected in inventory['artifacts'].items():
                if common.sha(Path(inventory['source_root'])/relative) != expected:
                    raise RuntimeError('Original source artifact changed during evaluation')
            files = ['results_by_seed.csv','comparison_summary.csv','per_ood_class.csv','aggregate.json','REPORT.md',
                     'RECOVERY_AUDIT.json','RECOVERY_NOTE.md','seed3407/COMPLETE.json','seed2027/COMPLETE.json','m14/COMPLETE.json']
            common.freeze_json(root/'COMPLETE.json', {'status':'complete', 'token':token,
                'artifacts':{n:common.sha(root/n) for n in files}})
            progress.update('complete', status='complete', report=str(root/'REPORT.md'))
        except BaseException as exc:
            progress.update('failed', status='failed', error=f'{type(exc).__name__}: {exc}',
                            note='Source weights untouched; do not restart training. Reuse this recovery command.')
            raise
        finally:
            if extractor is not None:
                extractor.close()


if __name__ == '__main__':
    main()
