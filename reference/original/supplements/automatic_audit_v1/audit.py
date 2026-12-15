#!/usr/bin/env python3
"""Whole-v23 automatic data audit; never import a network or score final tests."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import fcntl
import itertools
import multiprocessing
import os
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/'paper/tools/alignment_v1'))
import align as a
from hashes import ROLE_PREFIX,resolve_image,fingerprint,radius_pairs

ROOT=PROJECT/'results/automatic_data_audit_v1';DATA=PROJECT.parent/'dataset_v23'
EXPLAIN=PROJECT/'results/current_explanation_dev_v1/41bf7e5c5b535306'
EXPLAIN_SHA='65c7d80c48fc320850eee96bffb726013ddf9d57bc07562c4e80973fa4360cae'
OLD_CACHE=PROJECT/'results/xmix_dev_v1/5711d4190350fda3/cache'
DEVELOPMENT_LOCK=PROJECT/'paper/aligned_development_v1/310a59f5607aeee7/DEVELOPMENT_CONFIG_LOCK.json'
COUNTS=dict(train_id=90770,calibration_id=5698,threshold_id=5609,test_id=11492,train_aux=21489,ood_test=32579)
WORK_ROOT=None;WORK_PINNED=None


def log(message,**values):
    print(time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),message,
          ' '.join(f'{k}={v}' for k,v in values.items()),flush=True)


def write_csv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)


def manifest():
    if a.sha(a.MANIFEST)!=a.MANIFEST_SHA:raise RuntimeError('Manifest changed')
    rr=a.read_csv(a.MANIFEST)
    for r in rr:r['bytes']=int(r['bytes']);r['label_idx']=int(r['label_idx'])
    if Counter(r['role'] for r in rr)!=COUNTS or len({r['relative_path'] for r in rr})!=len(rr):
        raise RuntimeError('Unexpected manifest population')
    sets={prefix:{r['label'] for r in rr if ROLE_PREFIX[r['role']]==prefix} for prefix in ('ID','Train_OOD','Test_OOD')}
    if [len(sets[p]) for p in ('ID','Train_OOD','Test_OOD')]!=[36,10,15] or any(sets[x]&sets[y] for x,y in itertools.combinations(sets,2)):
        raise RuntimeError('Class-name isolation/count failed')
    return rr


def historical_inventory(rows):
    if a.sha(EXPLAIN/'COMPLETE.json')!=EXPLAIN_SHA:raise RuntimeError('Historical explanation lock changed')
    p=a.read_json(EXPLAIN/'protocol.json');c=a.read_json(EXPLAIN/'COMPLETE.json')
    if a.sha(EXPLAIN/'protocol.json')!=c['protocol_sha256']:raise RuntimeError('Historical explanation protocol changed')
    inventory=[]
    for role in ('train_id','calibration_id','train_aux'):
        rr=[r for r in rows if r['role']==role];paths=[];hashes=[]
        for start in range(0,len(rr),512):
            with np.load(OLD_CACHE/role/f'{start:07d}.npz',allow_pickle=False) as z:
                paths.extend(map(str,z['paths']));hashes.extend(map(str,z['image_sha256']))
        if paths!=[r['relative_path'] for r in rr] or len(paths)!=len(hashes):raise RuntimeError('Cached byte path order differs')
        inventory.extend(dict(path=r['relative_path'],role=role,label=r['label'],source_group=r['source_group'],
                              bytes=r['bytes'],image_sha256=h) for r,h in zip(rr,hashes,strict=True))
    if a.digest(inventory)!=p['image_inventory_sha256']:raise RuntimeError('Cached byte inventory changed')
    return inventory


def pin_and_snapshot(rows):
    keys=sorted({str(Path(*Path(r['relative_path']).parts[:2])) for r in rows})
    pinned={k:str((DATA/k).resolve(strict=True)) for k in keys};snapshot={}
    for r in rows:
        try:
            s=resolve_image(DATA,r,pinned).stat();snapshot[r['relative_path']]=[s.st_size,s.st_mtime_ns]
        except Exception:snapshot[r['relative_path']]=None
    return pinned,snapshot


def init_worker(root,pinned):
    global WORK_ROOT,WORK_PINNED
    WORK_ROOT=root;WORK_PINNED=pinned


def worker(job):
    row,expected,stat=job
    return fingerprint((row,WORK_ROOT,WORK_PINNED,expected,stat))


def scan(out,protocol,rows,expected,snapshot,workers):
    sharddir=out/'shards';sharddir.mkdir(exist_ok=True);all_results=[];began=time.monotonic();new_count=0
    token=a.digest(protocol)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker,initargs=(str(DATA),protocol['pinned_directories'])) as pool:
        for start in range(0,len(rows),500):
            stop=min(start+500,len(rows));rr=rows[start:stop];path=sharddir/f'{start:07d}.json'
            if path.exists():
                q=a.read_json(path)
                if (q['protocol']!=token or q['start']!=start or q['stop']!=stop
                        or [r['path'] for r in q['rows']]!=[r['relative_path'] for r in rr]):raise RuntimeError('Wrong audit resume shard')
            else:
                result=list(pool.map(worker,[(r,expected.get(r['relative_path']),snapshot[r['relative_path']]) for r in rr],chunksize=16))
                q=dict(protocol=token,start=start,stop=stop,rows=result);a.write_json(path,q);new_count+=len(rr)
            all_results.extend(q['rows'])
            elapsed=time.monotonic()-began;speed=new_count/elapsed if new_count else 0
            progress=dict(stage='image_fingerprints',processed=stop,total=len(rows),percent=100*stop/len(rows),
                          current_run_images_per_second=speed,eta_seconds=(len(rows)-stop)/speed if speed else None,
                          errors=sum(r['status']!='ok' for r in all_results))
            a.write_json(out/'progress.json',progress)
            log('SCAN',done=f'{stop}/{len(rows)}',percent=f'{progress["percent"]:.1f}',
                images_s=f'{speed:.1f}',eta_s=round(progress['eta_seconds']) if speed else 'unknown',errors=progress['errors'])
    return all_results


def pair_row(x,y,distance=None):
    return dict(path_a=x['path'],path_b=y['path'],role_a=x['role'],role_b=y['role'],
                label_a=x['label'],label_b=y['label'],cross_role=x['role']!=y['role'],
                cross_label=x['label']!=y['label'],phash_hamming=distance,
                dhash_hamming=(int(x['dhash64'],16)^int(y['dhash64'],16)).bit_count())


def duplicate_pairs(records,key):
    groups=defaultdict(list)
    for r in records:groups[r[key]].append(r)
    return [pair_row(x,y) for rr in groups.values() if len(rr)>1 for x,y in itertools.combinations(rr,2)]


def risk_summary(pairs):
    return dict(pairs=len(pairs),cross_role_pairs=sum(r['cross_role'] for r in pairs),
                cross_label_pairs=sum(r['cross_label'] for r in pairs),
                distinct_paths=len({r[k] for r in pairs for k in ('path_a','path_b')}))


def summarize(out,records,allrows):
    ok=[r for r in records if r['status']=='ok'];bad=[r for r in records if r['status']!='ok']
    write_csv(out/'image_fingerprints.csv',records)
    write_csv(out/'image_errors.csv',bad,['path','role','label','status','error'])
    exact=duplicate_pairs(ok,'image_sha256');pixels=duplicate_pairs(ok,'rgb_pixel_sha256')
    fields=list(pair_row(dict(path='',role='',label='',dhash64='0'),dict(path='',role='',label='',dhash64='0')))
    write_csv(out/'exact_byte_pairs.csv',exact,fields);write_csv(out/'exact_RGB_pixel_pairs.csv',pixels,fields)
    a.write_json(out/'progress.json',dict(stage='exact_radius_phash_candidates',processed=len(records),total=len(allrows)))
    near=[];role_counts=Counter();label_counts=Counter()
    for i,j,d in radius_pairs([int(r['phash64'],16) for r in ok]):
        r=pair_row(ok[i],ok[j],d);near.append(r)
        role_counts[tuple(sorted((r['role_a'],r['role_b'])))]+=1
        label_counts[tuple(sorted((r['label_a'],r['label_b'])))]+=1
    write_csv(out/'phash_radius4_candidates.csv',near,fields)
    write_csv(out/'phash_role_pair_counts.csv',[dict(role_a=k[0],role_b=k[1],candidate_pairs=n) for k,n in sorted(role_counts.items())],['role_a','role_b','candidate_pairs'])
    write_csv(out/'phash_label_pair_counts.csv',[dict(label_a=k[0],label_b=k[1],candidate_pairs=n) for k,n in sorted(label_counts.items())],['label_a','label_b','candidate_pairs'])
    groups=defaultdict(set)
    for r in allrows:groups[r['label'],r['source_group']].add(r['role'])
    group_overlap=[dict(label=k[0],source_group=k[1],roles='|'.join(sorted(v))) for k,v in groups.items() if len(v)>1]
    write_csv(out/'same_label_filename_group_overlap.csv',group_overlap,['label','source_group','roles'])
    summary=dict(images_expected=len(allrows),images_audited=len(records),decoded_ok=len(ok),image_errors=len(bad),
                 historical_cache_compared=sum(bool(r.get('historical_cached_sha256')) for r in records),
                 historical_cache_mismatches=sum(r.get('matches_historical_cache') is False for r in records),
                 exact_bytes=risk_summary(exact),exact_RGB_pixels=risk_summary(pixels),
                 phash_radius4_candidates=risk_summary(near),same_label_filename_group_cross_role=len(group_overlap),
                 label_name_sets_disjoint=True,human_review_performed=False,geological_ontology_verified=False,
                 physical_specimen_independence_verified=False,image_licensing_verified=False,
                 final_test_scored=False,neural_training=False,model_forward=False)
    summary['automatic_integrity_passed']=(not bad and not summary['historical_cache_mismatches']
        and not summary['exact_bytes']['cross_role_pairs'] and not summary['exact_bytes']['cross_label_pairs']
        and not summary['exact_RGB_pixels']['cross_role_pairs'] and not summary['exact_RGB_pixels']['cross_label_pairs'])
    summary['near_duplicate_free_claim_supported']=False
    a.write_json(out/'SUMMARY.json',summary)
    return summary


def report(out,s,mode):
    lines=['# 自动数据核验报告（2026-11-19）','',
        f'运行类型：{mode}。用户选择不做人工审核；未填写或冒充人工结论。正式图片只用于数据指纹计算，没有模型前向、性能评分或阈值选择。',
        '', '|核验项|结果|','|---|---:|',
        f"|已计算图片|{s['images_audited']:,} / {s['images_expected']:,}|",
        f"|严格解码及字节检查错误|{s['image_errors']}|",
        f"|历史特征字节库存对照数量|{s['historical_cache_compared']:,}|",
        f"|历史字节库存不匹配|{s['historical_cache_mismatches']}|",
        f"|字节重复：总对数 / 跨角色 / 跨标签|{s['exact_bytes']['pairs']} / {s['exact_bytes']['cross_role_pairs']} / {s['exact_bytes']['cross_label_pairs']}|",
        f"|完整RGB像素重复：总对数 / 跨角色 / 跨标签|{s['exact_RGB_pixels']['pairs']} / {s['exact_RGB_pixels']['cross_role_pairs']} / {s['exact_RGB_pixels']['cross_label_pairs']}|",
        f"|pHash<=4候选：总对数 / 跨角色 / 跨标签|{s['phash_radius4_candidates']['pairs']} / {s['phash_radius4_candidates']['cross_role_pairs']} / {s['phash_radius4_candidates']['cross_label_pairs']}|",
        f"|同标签文件名组跨角色|{s['same_label_filename_group_cross_role']}|",'',
        '精确重复与感知候选是不同层级证据。pHash枚举对固定64位半径完整，但不能证明没有裁剪、不同视角、复杂编辑或同标本照片。候选不自动等于标签错误。',
        '同角色内重复记录保留，不删除历史图片或修改训练数据；正式图片的数据审计读取单独披露，不能继续宣称图片从未读取。',
        '', '## 自动阶段结论','',
        f"自动完整性检查通过：{s['automatic_integrity_passed']}。这个值不表示地学标签、真实标本或版权已被确认，也不表示近重复清零。",
        '坏图、缓存字节变化、确切跨角色/跨标签重复若非零，需要先定位影响；程序不会自动重写划分或启动正式训练。感知候选可用冻结的开发预测补保守排除敏感性，不从正式OOD性能反向挑规则。',
        '', '## 不再要求人工填写的限制','',
        '地学本体、图像真值、采集来源/授权、物理标本独立性未由本程序验证。用户不做人工审核时，论文保留这些限制，解释性限于模型结构、精确logit分解和可复核决策，不声称物性因果或专家认证。',
        '', '## 下一步','',
        '完整自动扫描和必要的开发敏感性完成后，固定全部10类辅助、双历史Teacher、50轮0.2/1.0头以及同范围基线/消融，再交付正式训练/评价入口；不再搜索模块，不复跑历史开发批次。',
        '本轮没有执行正式训练/测试评分。smoke只核验流程，不能替代全量结论。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def verify(out):
    p,c=a.read_json(out/'protocol.json'),a.read_json(out/'COMPLETE.json')
    expected=('smoke_' if p['mode']=='smoke' else '')+a.digest(p)[:16]
    if out.name!=expected or a.sha(out/'protocol.json')!=c['protocol_sha256']:raise RuntimeError('Protocol differs')
    for k in ('final_test_scored','neural_training','model_forward'):
        if p[k] or c[k]:raise RuntimeError('Forbidden model action')
    for rel,h in p['sources'].items():
        if a.sha(a.inside(PROJECT,rel))!=h:raise RuntimeError('Audit source changed')
    if a.sha(a.MANIFEST)!=a.MANIFEST_SHA:raise RuntimeError('Manifest changed')
    if a.sha(DEVELOPMENT_LOCK)!=p['development_settings_lock_sha256']:raise RuntimeError('Development settings lock changed')
    for rel,h in c['artifacts'].items():
        if a.sha(a.inside(out,rel))!=h:raise RuntimeError('Audit artifact changed: '+rel)
    log('VERIFIED',output=out,artifacts=len(c['artifacts']))
    return c


def status(mode):
    pointer=ROOT/('LATEST_SMOKE.json' if mode=='smoke' else 'LATEST_RUN.json')
    if not pointer.exists():print('No audit run yet.');return
    out=Path(a.read_json(pointer)['output']);print('OUTPUT',out,flush=True)
    for name in ('progress.json','SUMMARY.json','FAILED.json'):
        if (out/name).exists():print(name,(out/name).read_text(),flush=True)
    print('COMPLETE',(out/'COMPLETE.json').exists(),flush=True)


def run(args):
    if args.status:status(args.mode);return
    if args.verify:
        out=Path(a.read_json(ROOT/('LATEST_SMOKE.json' if args.mode=='smoke' else 'LATEST_RUN.json'))['output']);verify(out);return
    if not args.allow_final_test_ood:raise RuntimeError('Explicit --allow-final-test-ood required for data-only full-protocol audit')
    if args.workers<1 or args.workers>16:raise ValueError('Workers must be 1..16')
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        settings=a.read_json(DEVELOPMENT_LOCK)
        if (not settings['development_settings_locked'] or settings['stageA_epochs']!=8
                or settings['stageB_epochs']!=50 or settings['absolute_weight']!=.2
                or settings['uniform_weight']!=1.):raise RuntimeError('Current development method must be locked before data-only final-role access')
        allrows=manifest();historical=historical_inventory(allrows);expected={r['path']:r['image_sha256'] for r in historical}
        rows=allrows
        if args.mode=='smoke':
            bins=defaultdict(list)
            for r in allrows:bins[r['role'],r['label']].append(r)
            selected={r['relative_path'] for rr in bins.values() for r in sorted(rr,key=lambda r:a.digest('auto-audit-smoke:'+r['relative_path']))[:2]}
            rows=[r for r in allrows if r['relative_path'] in selected]
        pinned,snapshot=pin_and_snapshot(rows)
        sources=[*HERE.glob('*.py'),HERE/'SPEC.md',PROJECT/'scripts/run_automatic_data_audit.sh',PROJECT/'paper/tools/alignment_v1/align.py']
        protocol=dict(version='automatic-data-audit-v1',mode=args.mode,manifest_sha256=a.MANIFEST_SHA,
            sources={str(p.relative_to(PROJECT)):a.sha(p) for p in sources},pinned_directories=pinned,
            image_stat_inventory_sha256=a.digest(snapshot),historical_byte_inventory_sha256=a.digest(historical),
            development_settings_lock_sha256=a.sha(DEVELOPMENT_LOCK),
            old_explanation_complete_sha256=EXPLAIN_SHA,rows=len(rows),workers=args.workers,shard_size=500,
            phash='gray32; ortho DCT2; low8x8; median excluding DC; 64bit',radius=4,
            case_selection='none; every manifest image',formal_image_bytes_read_for_audit=True,
            final_test_read=True,final_test_scored=False,neural_training=False,model_forward=False,
            manual_review_required_for_this_run=False,manual_review_performed=False)
        out=ROOT/(('smoke_' if args.mode=='smoke' else '')+a.digest(protocol)[:16]);out.mkdir(exist_ok=True)
        if (out/'COMPLETE.json').exists():verify(out);return
        a.write_json(out/'protocol.json',protocol);a.write_json(out/'IMAGE_STAT_INVENTORY.json',snapshot)
        a.write_json(ROOT/('LATEST_SMOKE.json' if args.mode=='smoke' else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        log('BEGIN DATA-ONLY AUDIT',output=out,images=len(rows),workers=args.workers)
        try:
            records=scan(out,protocol,rows,expected,snapshot,args.workers);s=summarize(out,records,rows);report(out,s,args.mode)
            if a.digest(pin_and_snapshot(rows)[1])!=protocol['image_stat_inventory_sha256']:raise RuntimeError('Image stat inventory changed during run')
            if a.digest(historical_inventory(allrows))!=protocol['historical_byte_inventory_sha256']:raise RuntimeError('Cached inventory changed during audit')
            for rel,h in protocol['sources'].items():
                if a.sha(PROJECT/rel)!=h:raise RuntimeError('Source changed while running')
            a.write_json(out/'progress.json',dict(stage='complete',processed=len(records),total=len(rows),automatic_integrity_passed=s['automatic_integrity_passed']))
            artifacts={str(p.relative_to(out)):a.sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('COMPLETE.json','FAILED.json')}
            a.write_json(out/'COMPLETE.json',dict(status='automatic_data_audit_computed',mode=args.mode,
                protocol_sha256=a.sha(out/'protocol.json'),formal_image_bytes_read_for_audit=True,
                final_test_scored=False,neural_training=False,model_forward=False,automatic_integrity_passed=s['automatic_integrity_passed'],artifacts=artifacts))
            verify(out);log('COMPLETE',output=out,integrity=s['automatic_integrity_passed'])
        except BaseException as exc:
            a.write_json(out/'FAILED.json',dict(error=repr(exc),final_test_scored=False,neural_training=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=('full','smoke'),default='full')
    p.add_argument('--allow-final-test-ood',action='store_true');p.add_argument('--workers',type=int,default=8)
    p.add_argument('--status',action='store_true');p.add_argument('--verify',action='store_true');run(p.parse_args())
