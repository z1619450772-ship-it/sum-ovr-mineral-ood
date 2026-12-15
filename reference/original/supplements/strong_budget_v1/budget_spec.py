"""Paired 50->100 epoch continuation. Immutable parents; development only."""
from dataclasses import asdict
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/strong_budget_dev_v1'
PARENT = PROJECT / 'results/strong_baselines_dev_v1/01d8fbea43d8e30e'
PARENT_COMPLETE_SHA = '587cf9d5d600c9514a2d11ed739a594ca9bc7e47fd25a0a1f3d055b11ef4367c'
sys.path.insert(0, str(PROJECT / 'supplements/strong_baselines_v1'))
from baseline_spec import (sha, digest, read_json, inside, SEEDS, FOLDS, HEAD_SEED,
    BY_NAME, EVAL_ROLES, METRICS, EXPECTED_PAIRS, reference_runtime, reference_location,
    assert_identity)

METHODS = ('sum_ovr', 'bindisc_bce', 'bindisc_mlp36',
           'energy_gap2_l010', 'imood_logit_adjust_l050')
SOURCE_EPOCH = 50


def scores_for(method):
    if method not in METHODS:
        raise ValueError('Unknown continuation method')
    return ('ovr',) if method == 'sum_ovr' else BY_NAME[method].scores


def configuration(mode):
    if mode not in ('full', 'smoke'):
        raise ValueError('Unknown mode')
    smoke = mode == 'smoke'
    seeds = [2027] if smoke else list(SEEDS)
    folds = ['fold1', 'fold4'] if smoke else list(FOLDS)
    budgets = [50, 51, 52] if smoke else [50, 75, 100]
    cells = len(seeds) * len(folds)
    return dict(seeds=seeds, folds=folds, budgets=budgets, target_epoch=budgets[-1],
        source_epoch=SOURCE_EPOCH, batch_size=32 if smoke else 256,
        continuations=cells*len(METHODS),
        new_training_epochs=cells*len(METHODS)*(budgets[-1]-SOURCE_EPOCH),
        rows=cells*len(budgets)*sum(len(scores_for(m)) for m in METHODS))


def source_info(ms, seed, fold, method):
    if seed not in SEEDS or fold not in FOLDS or method not in METHODS:
        raise ValueError('Non-allowlisted source model')
    if method == 'sum_ovr':
        source_folder, checkpoint = reference_location(ms, seed, fold, ms.MAIN)
        score_folder = PARENT / f'seed{seed}' / fold / 'sum_ovr_reference'
    else:
        source_folder = PARENT / f'seed{seed}' / fold / method
        checkpoint = source_folder / 'latest.pt'
        score_folder = source_folder
    return dict(checkpoint=checkpoint, history=source_folder/'history.json',
                score_folder=score_folder, source_folder=source_folder)


def collect_parent(rt, ms, inputs):
    from baseline_run import verify as verify_strong_parent
    if sha(PARENT/'COMPLETE.json') != PARENT_COMPLETE_SHA:
        raise RuntimeError('The pinned 100-head development parent changed')
    verify_strong_parent(PARENT)
    p,c=read_json(PARENT/'protocol.json'),read_json(PARENT/'COMPLETE.json')
    if c['new_heads']!=100 or c['rows']!=260 or p['mode']!='full':
        raise RuntimeError('Need the complete full-data 50-epoch parent')
    references={**p['reference_hashes'], **inputs.origin_hashes}
    for name in ('protocol.json', 'COMPLETE.json', 'summary.csv'):
        references[str(PARENT/name)] = sha(PARENT/name)
    index={}
    for seed in SEEDS:
        for fold in FOLDS:
            for method in METHODS:
                info=source_info(ms,seed,fold,method)
                for f in (info['checkpoint'],info['checkpoint'].with_suffix('.sha256'),info['history']):
                    references[str(f)]=sha(f)
                for score in scores_for(method):
                    folder=info['score_folder']/score
                    for name in ('metrics.json','threshold.json','dev_scores.npz'):
                        references[str(folder/name)]=sha(folder/name)
                ck=rt.load_torch(info['checkpoint'],references[str(info['checkpoint'])])
                validate_source(ck,method,seed,fold,rt.tensor_digest(inputs.by_seed[seed].base.ck['teacher_head']))
                # Match checkpoint history to its immutable JSON history as well.
                if ck['history'] != read_json(info['history']):
                    raise RuntimeError('Checkpoint and JSON histories disagree')
                index[(seed,fold,method)]=info
    return references,index,p


def validate_source(ck,method,seed,fold,initial_hash):
    if ck.get('epoch')!=50 or len(ck.get('history',[]))!=50 or 'optimizer' not in ck:
        raise RuntimeError('Need a complete 50-epoch checkpoint with optimizer')
    ident=ck.get('identity',{})
    if (ident.get('teacher_seed')!=seed or ident.get('fold')!=fold or ident.get('epochs')!=50
            or ident.get('head_seed')!=HEAD_SEED or ident.get('batch_size')!=256
            or ident.get('initial_sha256')!=initial_hash):
        raise RuntimeError('Source model identity mismatch')
    if method=='sum_ovr':
        if (ident.get('family')!='ovr' or ident.get('absolute_weight')!=.2
                or ident.get('uniform_weight')!=1. or ident.get('feature_route','equal')!='equal'):
            raise RuntimeError('Wrong main-method parameters')
    elif ident.get('arm')!=asdict(BY_NAME[method]) or ident.get('feature_route')!='equal12':
        raise RuntimeError('Wrong baseline variant or feature representation')
    for i,row in enumerate(ck['history']):
        if row.get('epoch')!=i+1 or row.get('optimizer_steps')!=(i+1)*355:
            raise RuntimeError('Historical epoch/optimizer-step sequence changed')
    groups=ck['optimizer']['param_groups']
    if len(groups)!=1:
        raise RuntimeError('Unexpected source optimizer groups')
    g=groups[0]
    if (g['lr']!=.001 or g['weight_decay']!=.01 or tuple(g['betas'])!=(.9,.999)
            or g['eps']!=1e-8 or g['amsgrad'] or g['maximize']):
        raise RuntimeError('Source AdamW hyperparameters changed')
    state=ck['optimizer']['state']
    if not state or len(state)!=len(g['params']) or any(float(v['step'])!=17750 for v in state.values()):
        raise RuntimeError('Source AdamW moments/step counters incomplete')


def validate_matrix(rows,mode):
    cfg=configuration(mode)
    expected={(s,f,m,k,b) for s in cfg['seeds'] for f in cfg['folds'] for m in METHODS
              for k in scores_for(m) for b in cfg['budgets']}
    actual=[(int(r['teacher_seed']),r['fold'],r['method'],r['score'],int(r['budget'])) for r in rows]
    if len(actual)!=len(set(actual)) or set(actual)!=expected or len(rows)!=cfg['rows']:
        raise RuntimeError('Missing/duplicated/non-registered paired-budget condition')
