"""Fixed extra final baselines; original formal archive remains read-only."""
from dataclasses import asdict
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
TRAIN_ROOT=PROJECT/'results/strong_final_train_v1'
EVAL_ROOT=PROJECT/'results/strong_final_append_v1'
WORK_ROOT=PROJECT/'results/strong_final_control_v1'
FINAL=PROJECT/'results/final_evaluation_v1/8b575a6699834599'
FINAL_COMPLETE_SHA='ef13008d99c5f217cd9603e9e1c10fd37fee6a56c2698bb58713bad7634d2d66'
ORIGINAL_ACCESS=PROJECT/'results/final_evaluation_v1/FORMAL_CONSUMPTION_LOCK.json'
APPEND_ACCESS=EVAL_ROOT/'APPEND_CONSUMPTION_LOCK.json'
DEV=PROJECT/'results/strong_baselines_dev_v1/01d8fbea43d8e30e'
BUDGET=PROJECT/'results/strong_budget_dev_v1/d4e2f4b642a5dc45'
BUDGET_COMPLETE_SHA='ec2a8775e822605737b375752e50a33d90f6814323ad5ec432804010f138f016'
MANIFEST=PROJECT/'manifests/v23_final/fold1.csv'
MANIFEST_SHA='58e264d7ea28f50a5f76eaaef9af42ffb7086b106530ae919480afedb36aa59d'
OLD_HEADS=PROJECT/'results/final_heads_train_v1/b9c9cc98d89ed815'
sys.path.insert(0,str(PROJECT/'supplements/strong_baselines_v1'))
from baseline_spec import (BY_NAME,SEEDS,HEAD_SEED,sha,digest,read_json,inside,reference_runtime)

METHODS=('bindisc_bce','bindisc_mlp36','energy_gap2_l010','imood_logit_adjust_l050')
ARMS=tuple(BY_NAME[m] for m in METHODS)
ROLES=('threshold_id','test_id','ood_test')
SCENARIOS=('original','strict_fixed_threshold','strict_ID_recalibrated')
ROLE_COUNTS={'threshold_id':5609,'test_id':11492,'ood_test':32579}
STRICT_COUNTS={'threshold_id':5560,'test_id':11360,'ood_test':32424}
MAIN='equal_complete_uni100'
METRICS=('macro_far','micro_far','worst_class_far','macro_auroc','micro_auroc','fpr_id_at_ood95',
    'macro_f1_k1','oscr_v2','threshold_id_acceptance','id_acceptance','tail_acceptance',
    'tail_correct_accepted','id_accuracy','id_macro_recall','id_macro_correct_accepted',
    'accepted_id_error','macro_far_at_id95_roc','far_ood_at_id95_roc')
DISPLAY={'bindisc_bce':'BinDisc (frozen features)', 'bindisc_mlp36':'Capacity-matched MLP-BinDisc',
    'energy_gap2_l010':'Energy-bounded (frozen features)',
    'imood_logit_adjust_l050':'ImOOD training correction (frozen-feature adaptation)'}


def method_name(method,score):
    if method not in METHODS or score not in BY_NAME[method].scores:
        raise ValueError('Unregistered final method/score')
    return 'strong_'+method+('_prior_norm' if score.endswith('_prior_norm') else '')


def configuration(smoke=False):
    n=1 if smoke else len(SEEDS)
    return dict(seeds=[2027] if smoke else list(SEEDS),epochs=2 if smoke else 50,
        batch_size=32 if smoke else 256,new_heads=n*len(METHODS),
        new_score_rows=n*sum(len(a.scores) for a in ARMS)*len(SCENARIOS),
        old_score_rows=0 if smoke else 114,combined_rows=21 if smoke else 156)


def guard_train(data,full=True):
    import numpy as np
    if set(data)!={'train_id','train_aux'}:raise RuntimeError('Only Train-ID and Train-Aux may train')
    for role,prefix,k,n in (('train_id','ID/',36,90770),('train_aux','Train_OOD/',10,21489)):
        a=data[role];x=np.asarray(a['features']);pp=list(map(str,a['paths']))
        if (x.shape!=(len(pp),768) or x.dtype!=np.float32 or not np.isfinite(x).all()
                or len(set(map(str,a['names'])))!=k or len(set(pp))!=len(pp)
                or any(not p.startswith(prefix) or '..' in Path(p).parts for p in pp)
                or (full and len(pp)!=n)):
            raise RuntimeError('Wrong full-Aux training role/count: '+role)
    if set(data['train_id']['names'])&set(data['train_aux']['names']):
        raise RuntimeError('ID and auxiliary label overlap')


def validate_new_rows(rows,smoke=False):
    cfg=configuration(smoke)
    expected={(s,method_name(a.name,k),q) for s in cfg['seeds'] for a in ARMS
              for k in a.scores for q in SCENARIOS}
    actual=[(int(r['teacher_seed']),r['method'],r['scenario']) for r in rows]
    if len(actual)!=len(set(actual)) or set(actual)!=expected or len(actual)!=cfg['new_score_rows']:
        raise RuntimeError('Incomplete, duplicated or extra appended evaluation condition')


def collect_development(inputs):
    """Only development artifacts and small formal metadata are checked here."""
    from baseline_run import verify as verify_development
    sys.path.insert(0,str(PROJECT/'supplements/strong_budget_v1'))
    from budget_run import verify as verify_budget
    if sha(BUDGET/'COMPLETE.json')!=BUDGET_COMPLETE_SHA:raise RuntimeError('Budget parent changed')
    verify_development(DEV);verify_budget(BUDGET)
    dp,bp=read_json(DEV/'protocol.json'),read_json(BUDGET/'protocol.json')
    refs={**dp['reference_hashes'],**bp['reference_hashes'],**inputs.origin_hashes}
    for root in (DEV,BUDGET):
        for name in ('protocol.json','COMPLETE.json','summary.csv'):
            refs[str(root/name)]=sha(root/name)
    return refs,{**dp['source_hashes'],**bp['source_hashes']}


def load_main_sources(rt,inputs,archive):
    index_path=OLD_HEADS/'MODEL_INDEX.json'
    expected=archive.protocol['origins'].get(str(index_path))
    if not expected or sha(index_path)!=expected:raise RuntimeError('Original final model index changed')
    index=read_json(index_path);result={};refs={str(index_path):expected}
    for seed in SEEDS:
        rr=[r for r in index if r['teacher_seed']==seed and r['method']==MAIN]
        if len(rr)!=1:raise RuntimeError('Missing original full-Aux main model')
        p=Path(rr[0]['checkpoint']);h=archive.protocol['origins'].get(str(p))
        if not h or sha(p)!=h:raise RuntimeError('Original final main checkpoint changed')
        ck=rt.load_torch(p,h);ident=ck['identity']
        wanted=dict(teacher_seed=seed,fold='all_aux10',feature_route='equal',epochs=50,
                    head_seed=HEAD_SEED,batch_size=256)
        if (ck['epoch']!=50 or len(ck['history'])!=50 or any(ident.get(k)!=v for k,v in wanted.items())
                or ident['initial_sha256']!=rt.tensor_digest(inputs.by_seed[seed].base.ck['teacher_head'])):
            raise RuntimeError('Old main model is not the matched full-Aux50 reference')
        result[seed]=ck;refs[str(p)]=h;refs[str(p.with_suffix('.sha256'))]=sha(p.with_suffix('.sha256'))
    return result,refs
