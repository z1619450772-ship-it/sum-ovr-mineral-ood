from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from mineral_ftof.submission_eval import (oscr_v2, fpr_at_95, evaluate, hacm_scores,
    veto_scores, global_knn, fit_mahalanobis, mahalanobis_score, paired_group_far_ci)
from mineral_ftof.fusion import calibrated_boundary_margin, empirical_id_cdf


def test_oscr_perfect_reverse_and_ties():
    assert oscr_v2([3,4],[0,1],[0,1],[1,2]) == 1
    assert oscr_v2([1,2],[0,1],[0,1],[3,4]) == 0
    assert oscr_v2([1,1],[0,1],[0,1],[1,1]) == .5
    assert oscr_v2([3,4],[0,1],[1,0],[1,2]) == 0


def test_oscr_matches_explicit_threshold_path():
    rng = np.random.default_rng(2)
    a,b = rng.integers(0,8,100),rng.integers(0,8,73)
    y,p = rng.integers(0,3,100),rng.integers(0,3,100)
    thresholds = np.r_[np.inf,np.unique(np.r_[a,b])[::-1]]
    x = [(b>=t).mean() for t in thresholds]
    c = [((a>=t)&(y==p)).mean() for t in thresholds]
    assert oscr_v2(a,y,p,b) == pytest.approx(np.trapz(c,x))


def test_fpr_orientation():
    assert fpr_at_95([3,4],[1,2]) == 0
    assert fpr_at_95([1,2],[3,4]) == 1


def test_global_knn_bruteforce():
    rng = np.random.default_rng(9)
    q,m = rng.normal(size=(11,7)),rng.normal(size=(55,7))
    sims = (q/np.linalg.norm(q,axis=1)[:,None]) @ (m/np.linalg.norm(m,axis=1)[:,None]).T
    assert np.allclose(global_knn(q,m,k=5,chunk=3),np.sort(sims,axis=1)[:,-5],atol=1e-6)
    with pytest.raises(ValueError):
        global_knn(q,m,k=56)


def test_mahalanobis_bruteforce():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(90,7)); y = np.arange(90)%3
    means,precision,shrink = fit_mahalanobis(x,y,3)
    q = rng.normal(size=(9,7))
    expected = [-min((v-m)@precision@(v-m) for m in means) for v in q]
    assert 0<=shrink<=1
    assert np.allclose(mahalanobis_score(q,means,precision,chunk=4),expected)


def test_hacm_decision_and_no_test_fitting():
    rng = np.random.default_rng(19)
    pred = {r:np.arange(300)%3 for r in ('calibration_id','threshold_id','test_id')}
    raw = {r:rng.normal(size=300) for r in pred}
    score,_ = hacm_scores(raw,pred,3)
    cut = np.quantile(raw['threshold_id'],.05)
    for r in raw:
        assert np.array_equal(score[r]>=0,raw[r]>=cut)
    changed = {**raw,'test_id':raw['test_id']+100}
    new,_ = hacm_scores(changed,pred,3)
    assert np.array_equal(score['threshold_id'],new['threshold_id'])


def test_ecdf_anchor_tie_and_veto():
    reference = np.array([1.,2.,3.])
    raw = np.array([1.1,1.4,1.5,1.6])
    boundary = empirical_id_cdf(reference,[1.5])
    margin = calibrated_boundary_margin(empirical_id_cdf(reference,raw),raw,
                  np.zeros(len(raw),dtype=int),boundary,1.5)
    assert np.array_equal(margin>=0,raw>=1.5)
    anchor = {'threshold_id':np.r_[-np.ones(5),np.ones(95)],'test_id':margin}
    aux = {'threshold_id':np.linspace(0,1,100),'test_id':np.array([1.,1.,0.,1.])}
    result,_ = veto_scores(anchor,aux,.94)
    for r in anchor:
        assert np.all((result[r]>=0) <= (anchor[r]>=0))


def test_bootstrap_pairing_and_class_weighting():
    names = np.array(['a']*10+['b']*90)
    groups = np.array([str(i//2) for i in range(100)])
    reference = np.ones(100,dtype=bool)
    candidate = np.r_[np.zeros(10,dtype=bool),np.ones(90,dtype=bool)]
    ci = paired_group_far_ci(reference,candidate,names,groups,repeats=100)
    assert ci['delta_macro_far_reference_minus_candidate'] == .5
    assert ci['ci95'] == [.5,.5]
    same = paired_group_far_ci(candidate,candidate,names,groups,repeats=100)
    assert same['ci95'] == [0,0]


def load_runner():
    scripts = Path(__file__).resolve().parents[1]/'scripts'
    sys.path.insert(0,str(scripts))
    try:
        spec = importlib.util.spec_from_file_location('submission_runner_test',scripts/'run_submission_minimal.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def synthetic_fixture(runner):
    rng = np.random.default_rng(21)
    classes = ['A','B','C']; k,d = 3,8
    arrays,rows = {},{}
    for role in ('train_id',*runner.ROLES):
        n = 180 if role=='train_id' else 300
        y = np.arange(n)%k
        x = rng.normal(0,.25,(n,d)).astype('float32')
        x[np.arange(n),y] += 4+rng.random(n)
        if role.startswith('ood_'):
            x[:,:3] -= 2
        names = np.array([classes[i] if not role.startswith('ood_') else 'unknown'+str(i) for i in y])
        paths = np.array([f'{role}/{i}.jpg' for i in range(n)])
        labels = np.full(n,-1) if role.startswith('ood_') else y
        arrays[role] = {'features':x,'labels':labels,'names':names,'paths':paths}
        rows[role] = [{'label':names[i],'label_idx':int(labels[i]),'relative_path':paths[i],
                       'source_group':str(i//3)} for i in range(n)]
    w = torch.zeros(k,d); w[:,:k] = torch.eye(k)
    state = {'linear.weight':w,'linear.bias':torch.zeros(k)}
    checkpoint = {'classes':classes,'teacher_head':state,**{key:state for key in runner.HEADS.values()}}
    return arrays,rows,checkpoint


def test_end_to_end_synthetic_without_gpu_or_real_images(tmp_path):
    runner = load_runner()
    arrays,rows,ck = synthetic_fixture(runner)
    methods,pred,meta,evidence = runner.build_methods({'id':arrays,'oe':arrays},{'id':ck,'oe':ck},device='cpu')
    assert len(methods)==28
    protocol = {'classes':ck['classes'],'train_counts_full':{'A':60,'B':60,'C':60},
                'bootstrap_repeats':100,'limitations':['synthetic test only']}
    old = {}
    for v in ('v23','v24'):
        old[v] = {'config':{'energy_raw_threshold':meta['energy_raw_threshold'],
                            'auxiliary_veto_threshold':meta['eabv_94']['auxiliary_threshold']},'methods':{}}
        for new,legacy in [('id_energy','id_energy_raw'),('oe_hacm','oe_hacm_recomputed'),
                           ('eabv_94','energy_anchored_bounded_oe_hacm_knn_veto')]:
            m = methods[new]
            metric = evaluate(m['scores'],m['prediction'],arrays,ck['classes'],protocol['train_counts_full'],m['threshold'],f'ood_{v}')
            old[v]['methods'][legacy] = {'macro_far':metric['macro_far'],
                'macro_auroc_id_positive':metric['macro_auroc'],'standard_fpr95':metric['fpr_id_at_ood95'],
                'id_acceptance':metric['id_acceptance']}
    out = runner.report(tmp_path,protocol,methods,pred,meta,evidence,arrays,rows,old)
    assert out['historical_replay']['passed_tolerance_5e_4']
    assert (tmp_path/'REPORT.md').is_file()
    assert len(out['datasets']['v23'])==28
    saved = json.loads((tmp_path/'metrics.json').read_text())
    assert saved['datasets']['v23']['oe_hacm']['macro_far']==saved['datasets']['v23']['oe_ovr_hard_aligned']['macro_far']
    with np.load(tmp_path/'scores_ood_v24.npz',allow_pickle=False) as cache:
        assert len(cache['source_groups'])==300
    # Re-running the exact data with a wrong historical reference must fail closed.
    old['v23']['methods']['id_energy_raw']['macro_far'] += .01
    with pytest.raises(RuntimeError,match='Historical replay'):
        runner.report(tmp_path,protocol,methods,pred,meta,evidence,arrays,rows,old)
