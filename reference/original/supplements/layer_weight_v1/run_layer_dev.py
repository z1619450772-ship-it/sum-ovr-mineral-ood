"""Matched development comparison; independent of all final-test artifacts."""
import argparse
import os
from pathlib import Path
import sys
import gc
import json
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/'results/layer_weight_dev_v1'
sys.path.insert(0,str(PROJECT/'supplements/matched_ablation_v1'))
from matched_runner import (runtime, prepare_extra, guard_data, MAIN, HEAD_SEED, STANDARD_FOLDS,
    EVAL_ROLES, FOLDS, reference, validate_checkpoint, snapshot_sources, sha, read_json)
rt=runtime()
from layers import ARMS, prepare_dense, mapped
from fit_layers import fit, assess, METRICS
from xmix_cache import ALLOWED
from closure_spec import EXPECTED_PAIRS
from common import write_json, freeze_json, digest

WEIGHT_SHA='0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
SEEDS=(3407,2027)


def run_seed(args, inputs, seed, out, progress, token, records):
    folder=out/f'seed{seed}'
    folder.mkdir(exist_ok=True)
    print(f'[DATA] {seed} checking development shards')
    with progress.heartbeat('loading',teacher_seed=seed):
        parents,views,banks,audit=rt.load_development(inputs,seed,args.smoke,progress)
    write_json(folder/'input_audit.json',audit)
    dense,weights=prepare_dense(inputs,seed,parents,banks,views,folder,args,progress)
    initial=inputs.by_seed[seed].base.ck['teacher_head']
    teacher=rt.LinearTeacher(initial,args.device)
    for fold in args.folds:
        prep=(rt.prepare_fold(inputs,seed,parents,banks,fold,args.smoke) if fold in STANDARD_FOLDS
              else prepare_extra(rt,inputs,seed,parents,banks,fold))
        data,arrays,_,split=prep
        guard_data(data,arrays,fold)
        freeze_json(folder/fold/'split.json',split)
        ref=reference(seed,fold,MAIN)
        ck=rt.load_torch(ref['checkpoint'])
        validate_checkpoint(ck,ref,MAIN,seed,rt.tensor_digest(initial))
        if not args.smoke and read_json(ref['folder'].parent/'data_audit.json')!=split:
            raise RuntimeError('Historical fold mismatch')
        expected=None if args.smoke else ck['history']
        pred={r:rt.logits(teacher,arrays[r]['features'],args.device).argmax(1) for r in EVAL_ROLES}
        sources={r:mapped(dense,a) for r,a in {**data,**arrays}.items()}
        for method in ARMS:
            cell=folder/fold/method
            cell.mkdir(parents=True,exist_ok=True)
            ident=dict(seed=seed,fold=fold,method=method,run=token)
            model,history=fit(rt,cell,ident,initial,data,sources,weights,expected,args,len(records)+1)
            if expected is None:
                expected=history
            alpha=history[-1]['alpha']
            values=assess(rt,model,method,alpha,sources,arrays,pred,inputs,args.device)
            if not args.smoke and method=='equal12':
                frozen=read_json(ref['metrics']['ovr'])
                difference={k:100*(values[k]-frozen[k]) for k in ('macro_far','macro_auroc','id_acceptance')}
                write_json(cell/'repeat_minus_historical_pp.json',difference)
                print('[REPEAT] pp vs historical',difference)
            row=dict(teacher_seed=seed,fold=fold,method=method,smoke=args.smoke,
                     **values,**{f'w{i+1}':v for i,v in enumerate(alpha)})
            write_json(cell/'metrics.json',row)
            rt.write_csv(cell/'weights.csv',[dict(epoch=h['epoch'],loss=h['loss'],
                **{f'w{i+1}':v for i,v in enumerate(h['alpha'])}) for h in history])
            records.append(row)
            rt.write_csv(out/'cells.csv',records)
            print(f"[EVAL {len(records)}/{args.jobs}] {seed}/{fold}/{method} FAR={values['macro_far']:.4%} "
                  f"AUROC={values['macro_auroc']:.4%} ID={values['id_acceptance']:.4%}")
        report(records,out,args.smoke)


def report(rows,out,smoke):
    by_key={(r['teacher_seed'],r['fold'],r['method']):r for r in rows}
    if len(by_key)!=len(rows):
        raise RuntimeError('Duplicate results')
    summary,delta=[],[]
    for method in ARMS:
        selected=[r for r in rows if r['method']==method]
        summary.append(dict(method=method,n=len(selected),**{k:float(np.mean([r[k] for r in selected]))
                             for k in METRICS}))
        if method=='equal12':
            continue
        for r in selected:
            base=by_key[r['teacher_seed'],r['fold'],'equal12']
            delta.append(dict(teacher_seed=r['teacher_seed'],fold=r['fold'],method=method,
                              **{k:100*(r[k]-base[k]) for k in METRICS}))
    rt.write_csv(out/'summary.csv',summary)
    rt.write_csv(out/'paired_delta_pp.csv',delta)
    lines=['# '+('仅限技术检查，不得引用' if smoke else '固定模型开发折：层权重与层数敏感性'),
           '',f'已完成 {len(rows)} 个开发单元；下表为百分数，双模型与折等权平均。共享样本，不能视为独立重复。',
           '', '|融合|单元|宏 FAR↓|对齐 ID95 FAR↓|宏 AUROC↑|OSCR↑|已知接受|尾类正确且接受|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"|{r['method']}|{r['n']}|"+'|'.join(f'{100*r[k]:.3f}' for k in METRICS[:6])+'|')
    lines.extend(['','相对等权的差（方法减等权，负值表示 FAR 更低）：',''])
    for method in ARMS[1:]:
        d=[r['macro_far'] for r in delta if r['method']==method]
        lines.append(f'- {method}：平均 {np.mean(d):+.3f} pp，{sum(x<0 for x in d)}/{len(d)} 个单元误收更低。')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['smoke','run','check'])
    args=ap.parse_args()
    args.device='cuda'
    args.smoke=args.mode=='smoke'
    args.epochs,args.batch_size=(2,32) if args.smoke else (50,256)
    args.folds=('fold1','fold4') if args.smoke else FOLDS
    args.jobs=len(SEEDS)*len(args.folds)*len(ARMS)
    args.extract_batch=64
    args.workers=0 if args.smoke else 4
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    # Match the archived DINO patch convolution; matmul TF32 remains off.
    torch.backends.cudnn.allow_tf32=True
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    print('[PREFLIGHT]',torch.cuda.get_device_name(),args.mode,'validating feature and head provenance')
    args.backbone=sha(PROJECT/'weights/dinov2_vitb14_pretrain.pth')
    if args.backbone!=WEIGHT_SHA:
        raise RuntimeError('DINO checkpoint changed')
    inputs=rt.BaselineInputs()
    refs={}
    for s in SEEDS:
        for f in FOLDS:
            ref=reference(s,f,MAIN)
            validate_checkpoint(rt.load_torch(ref['checkpoint']),ref,MAIN,s,
                                rt.tensor_digest(inputs.by_seed[s].base.ck['teacher_head']))
            for path in [ref['checkpoint'],ref['metrics']['ovr'],ref['folder'].parent/'data_audit.json']:
                refs[str(path)]=sha(path)
    if args.mode=='check':
        print('CHECK OK: two frozen Teachers, ten development anchors; no training')
        return
    sources=snapshot_sources(inputs,rt)
    launch='scripts/run_layer_weights.sh'
    sources[launch]=sha(PROJECT/launch)
    protocol=dict(version=1,smoke=args.smoke,teachers=list(SEEDS),folds=list(args.folds),
                  pairs=list(map(list,EXPECTED_PAIRS)),arms=list(ARMS),head_seed=HEAD_SEED,
                  epochs=args.epochs,batch_size=args.batch_size,lr=.001,decay=.01,loss=[.2,1.],
                  features=list(ALLOWED),backbone=args.backbone,extract_batch=args.extract_batch,
                  torch=str(torch.__version__),cudnn_tf32=True,matmul_tf32=False,
                  sources=sources,origins=inputs.origin_hashes,
                  reference_hashes=refs,final_test_read=False,backbone_trained=False)
    token=digest(protocol)
    out=ROOT/(('smoke_' if args.smoke else 'run_')+token[:16])
    out.mkdir(parents=True,exist_ok=True)
    freeze_json(out/'protocol.json',protocol)
    write_json(ROOT/('SMOKE.json' if args.smoke else 'LATEST.json'),dict(output=str(out)))
    print('OUTPUT:',out)
    if (out/'COMPLETE.json').exists():
        for name,h in read_json(out/'COMPLETE.json')['artifacts'].items():
            if sha(out/name)!=h:raise RuntimeError(f'Changed artifact {name}')
        print('ALREADY COMPLETE',out)
        return
    progress=rt.Progress(out)
    records=[]
    for seed in SEEDS:
        run_seed(args,inputs,seed,out,progress,token,records)
        gc.collect()
        torch.cuda.empty_cache()
    if len(records)!=args.jobs:
        raise RuntimeError('Incomplete matrix')
    inputs.verify_unchanged()
    if any(sha(PROJECT/p)!=h for p,h in sources.items()) or any(sha(Path(p))!=h for p,h in refs.items()):
        raise RuntimeError('Source or anchor changed')
    files=[p for p in out.rglob('*') if p.is_file() and 'cache' not in p.parts
           and p.name not in ('progress.json','COMPLETE.json')]
    write_json(out/'COMPLETE.json',dict(smoke=args.smoke,rows=len(records),final_test_read=False,
               artifacts={str(p.relative_to(out)):sha(p) for p in files}))
    print((out/'REPORT.md').read_text())
    print('COMPLETE:',out)

if __name__=='__main__':
    main()
