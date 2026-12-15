import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torchvision.transforms import Compose,Resize,ToTensor


def script(name):
    folder=Path(__file__).resolve().parents[1]/'scripts'
    sys.path.insert(0,str(folder))
    try: return importlib.import_module(name)
    finally: sys.path.remove(str(folder))


def test_sampling_is_score_blind_deterministic_and_group_unique():
    u=script('sumovr_paper_utils')
    rows=[{'label':label,'relative_path':f'{label}/{i}.jpg','source_group':f'g{i//2}','score':i}
          for label in ('a','b') for i in range(20)]
    one=u.select_rows(rows,4)
    two=u.select_rows([{**r,'score':999-r['score']} for r in reversed(rows)],4)
    assert [r['relative_path'] for r in one]==[r['relative_path'] for r in two]
    assert len(one)==8
    assert len({(r['label'],r['source_group']) for r in one})==8
    with pytest.raises(ValueError): u.select_rows(rows,0)


@pytest.mark.parametrize('condition',['clean','jpeg80','jpeg50','brightness080','brightness120','crop090','stress_blur3_lowres32'])
def test_perturbation_deterministic_rgb_and_input_unchanged(condition):
    u=script('sumovr_paper_utils'); rng=np.random.default_rng(3)
    a=rng.integers(0,256,(31,43,3),dtype=np.uint8); image=Image.fromarray(a)
    one=u.perturb(image,condition); two=u.perturb(image,condition)
    assert one.mode=='RGB' and np.array_equal(np.array(one),np.array(two))
    assert np.array_equal(np.array(image),a)
    if condition=='clean': assert np.array_equal(np.array(one),a)
    if condition=='crop090': assert one.size==(39,28)


def test_clean_replay_catches_decision_changes_even_inside_tolerance():
    u=script('sumovr_paper_utils')
    raw={r:{m:np.array([.5,.7]) for m in u.METHODS} for r in u.ROLES}
    pred={r:np.array([0,1]) for r in u.ROLES}; cuts={m:.5 for m in u.METHODS}
    assert u.clean_replay(raw,pred,raw,pred,cuts)
    changed={r:{m:x.copy() for m,x in s.items()} for r,s in raw.items()}
    changed['test_id']['sum_ovr'][0]-=1e-6
    with pytest.raises(RuntimeError,match='replay'): u.clean_replay(changed,pred,raw,pred,cuts)


def test_cpu_end_to_end_conditions_fixed_thresholds_and_casebook(tmp_path):
    u=script('sumovr_paper_utils'); m=script('run_sumovr_paper_completion')
    torch.manual_seed(9); rng=np.random.default_rng(9)
    roots={r:tmp_path/'images' for r in u.ROLES}; rows={}; classes=['a','b','c']
    for role in u.ROLES:
        rr=[]; folder=roots[role]/role; folder.mkdir(parents=True)
        for i in range(9):
            path=f'{role}/{i}.png'; Image.fromarray(rng.integers(0,256,(16,16,3),dtype=np.uint8)).save(roots[role]/path)
            ood=role.startswith('ood_')
            rr.append({'label':f'u{i%2}' if ood else classes[i%3],'label_idx':-1 if ood else i%3,
                       'source_group':str(i),'relative_path':path})
        rows[role]=rr
    transform=Compose([Resize((8,8)),ToTensor()])
    backbone=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(3*8*8,4))
    heads={n:torch.nn.Linear(4,3) for n in ('teacher','hard_020','sum_ovr')}
    args=SimpleNamespace(batch_size=7,workers=0)
    cuts={'energy':1.,'hard_020':.5,'sum_ovr':.5}
    protocol={'classes':classes,'train_counts_full':{c:10 for c in classes},'thresholds':cuts}
    th={n:np.linspace(0,2,20) for n in u.METHODS}
    results={}; disagreements={}; out=tmp_path/'output'; out.mkdir()
    for condition in u.CONDITIONS:
        raw,pred,t,z=m.infer_condition(backbone,transform,heads,rows,roots,condition,args,'cpu')
        results[condition]=m.report_condition(condition,raw,pred,rows,th,protocol)
        ev=m.evidence_rows(t,z,rows,classes,cuts['sum_ovr'])
        disagreements[condition]=u.disagreement_stats(ev)
        assert all(r['true_label']==rows[r['role']][int(Path(r['path']).stem)]['label'] for r in ev)
        if condition=='clean': m.write_casebook(out,ev,roots)
        for v in ('v23','v24'):
            assert all(results[condition][v][n]['threshold']==cuts[n] for n in u.METHODS)
    m.finish_report(out,protocol,results,disagreements)
    d=json.loads((out/'metrics.json').read_text())
    assert len(d['conditions'])==7
    assert len((out/'summary.csv').read_text(encoding='utf-8-sig').splitlines())==43
    assert (out/'CASEBOOK.html').is_file()
    assert '人工解释字段空白' in (out/'REPORT.md').read_text()
    assert 'human_review' in (out/'case_review_template.csv').read_text(encoding='utf-8-sig')


def test_disagreement_empty_groups_and_error_rates():
    u=script('sumovr_paper_utils')
    assert u.disagreement_stats([])['accepted_disagree']['error_rate'] is None
    rows=[{'role':'test_id','accepted':True,'teacher_expert_disagree':False,'prediction':'a','true_label':'a'},
          {'role':'test_id','accepted':True,'teacher_expert_disagree':True,'prediction':'b','true_label':'a'}]
    s=u.disagreement_stats(rows)
    assert s['accepted_agree']['error_rate']==0
    assert s['accepted_disagree']['error_rate']==1
