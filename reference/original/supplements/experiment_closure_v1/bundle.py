#!/usr/bin/env python3
"""Resource-serialized orchestration of two scientifically independent batches."""
from pathlib import Path
import argparse
import datetime
import fcntl
import json
import os
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LOGS = PROJECT / 'logs/experiment_closure_bundle_v1'
WEIGHTS = PROJECT / 'scripts/run_weight_sensitivity.sh'
CLOSURE = HERE / 'closure_runner.py'
sys.path.insert(0, str(HERE))
from closure_spec import ROOT, planned, read_json, sha


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def call(command, logfile):
    print('[COMMAND]', ' '.join(map(str, command)), flush=True)
    with logfile.open('a', encoding='utf-8') as f:
        process = subprocess.Popen(command, cwd=PROJECT.parent, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                f.write(line); f.flush()
            return process.wait()
        except BaseException:
            # The subprocess inherits this bundle's process group; forward interruption,
            # wait for checkpoint-safe Python failure handling and never leave an orphan.
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
            raise


def completed_pointer(root, kind):
    name = {'full': 'LATEST_RUN.json', 'smoke': 'LATEST_SMOKE.json', 'replay': 'LATEST_REPLAY.json'}[kind]
    p = root / name
    if not p.exists():
        return None
    out = Path(read_json(p)['output'])
    complete = out / 'COMPLETE.json'
    return dict(output=str(out), complete_sha256=sha(complete)) if complete.exists() else None


def run(args):
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    work = LOGS / f'bundle_{stamp}_{os.getpid()}'
    work.mkdir()
    state = dict(status='running', pid=os.getpid(), mode=args.mode,
        updated_unix=time.time(), work=str(work), phases=[],
        full_plan=dict(weight_heads=42, closure_heads=34, total_new_heads=76, normalized_fits=4),
        final_test_read=False, v24_read=False, backbone_trained=False)
    write_json(LOGS / 'LATEST_BUNDLE.json', dict(work=str(work)))

    def save():
        state['updated_unix'] = time.time()
        write_json(work / 'state.json', state)

    save()
    if args.mode == 'check':
        commands = [('closure_preflight', [sys.executable, str(CLOSURE), '--check-only', '--device', args.device]),
                    ('weights_preflight', ['bash', str(WEIGHTS), 'check', '--device', args.device])]
    elif args.mode == 'smoke':
        commands = [('closure_technical_smoke', [sys.executable, str(CLOSURE), '--smoke', '--device', args.device]),
                    ('weights_technical_smoke', ['bash', str(WEIGHTS), 'smoke', '--device', args.device])]
    elif args.mode == 'replay':
        commands = [('closure_strict_replay', [sys.executable, str(CLOSURE), '--replay-only', '--device', args.device]),
                    ('weights_strict_replay', ['bash', str(WEIGHTS), 'replay', '--device', args.device])]
    else:
        commands = [('closure_34heads_and_normalized_statistics', [sys.executable, str(CLOSURE), '--device', args.device]),
                    ('weights_42heads', ['bash', str(WEIGHTS), 'run', '--device', args.device])]
    try:
        for name, command in commands:
            record = dict(name=name, status='running', started_unix=time.time(), log=str(work / (name + '.log')))
            state['phases'].append(record); save()
            print(f'\n[PHASE {len(state["phases"])}/{len(commands)}] {name}', flush=True)
            code = call(command, Path(record['log']))
            record.update(returncode=code, ended_unix=time.time(), status='complete' if code == 0 else 'failed')
            save()
            if code:
                print('[WARNING] 本阶段失败，保留日志；另一独立阶段仍执行。失败不会被计为完成。', flush=True)
        state['status'] = 'complete' if all(p['status'] == 'complete' for p in state['phases']) else 'failed'
        if args.mode != 'check':
            state['outputs'] = dict(closure=completed_pointer(ROOT, args.mode),
                weights=completed_pointer(PROJECT / 'results/weight_sensitivity_dev_v1', args.mode))
        save()
        report = ['# 开发补实验批次状态', '', f"模式：{args.mode}；状态：{state['status']}。",
            '两阶段没有结果选择依赖，只因单GPU和内存/缓存开销顺序运行。', '',
            '|阶段|状态|返回码|', '|---|---|---:|']
        report += [f"|{r['name']}|{r['status']}|{r.get('returncode', '')}|" for r in state['phases']]
        report += ['', '完整模式：42个权重小头＋34个消融/留出覆盖小头，另拟合4个归一化协方差模型。',
            '不读取正式测试，不自动选权重、不自动进入P4。smoke/replay不属于完整性能实验。']
        (work / 'REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
        print('[BUNDLE]', state['status'], work, flush=True)
        if state['status'] != 'complete':
            raise SystemExit(1)
    except BaseException as exc:
        state.update(status='failed', error=repr(exc)); save(); raise


def status():
    if (LOGS / '.worker.lock').exists():
        with (LOGS / '.worker.lock').open('a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                print('bundle worker lock: idle (old PID alone is not proof of running)', flush=True)
            except BlockingIOError:
                print('bundle worker lock: HELD, a bundle worker is active', flush=True)
    p = LOGS / 'LATEST_BUNDLE.json'
    if p.exists():
        work = Path(read_json(p)['work'])
        print(json.dumps(read_json(work / 'state.json'), ensure_ascii=False, indent=2), flush=True)
    else:
        print('No bundle has run yet.', flush=True)
    subprocess.run([sys.executable, str(CLOSURE), '--status'], check=True)
    subprocess.run(['bash', str(WEIGHTS), 'status'], check=True)


def verify():
    p = LOGS / 'LATEST_BUNDLE.json'
    if not p.exists():
        raise RuntimeError('No bundle to verify')
    work = Path(read_json(p)['work'])
    state = read_json(work / 'state.json')
    if state['status'] != 'complete' or state['mode'] == 'check':
        raise RuntimeError('This bundle is not a completed result-producing batch')
    from closure_spec import verify_output as verify_closure
    from weight_spec import verify_output as verify_weights
    for key, fn in (('closure', verify_closure), ('weights', verify_weights)):
        item = state['outputs'][key]
        if item is None:
            raise RuntimeError('Missing completed ' + key)
        out = Path(item['output'])
        if sha(out / 'COMPLETE.json') != item['complete_sha256']:
            raise RuntimeError('Bundle completion pointer changed')
        done = fn(out)
        if done['mode'] != state['mode']:
            raise RuntimeError('Smoke/replay/full mode mismatch')
        print('VERIFIED', key, state['mode'], out, flush=True)
    print('BUNDLE VERIFIED; mode=' + state['mode'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('full', 'check', 'smoke', 'replay', 'status', 'verify'))
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = p.parse_args()
    if args.mode == 'status':
        status()
    elif args.mode == 'verify':
        verify()
    else:
        run(args)


if __name__ == '__main__':
    main()
