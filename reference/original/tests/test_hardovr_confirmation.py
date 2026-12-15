from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mineral_ftof.hardovr_confirmation import train_head, decision_evidence, HEAD_SPECS
from mineral_ftof.models import LinearHead
from mineral_ftof.ovr import train_ovr_head, ovr_aux_loss


@pytest.mark.parametrize('mode,weight',[('none',0.),('mean',.2),('hard',.2)])
def test_training_exactly_matches_previous_implementation(mode,weight):
    rng = np.random.default_rng(23)
    x = rng.normal(size=(19,5)).astype('float32'); y = np.arange(19)%3
    a = rng.normal(size=(9,5)).astype('float32'); g = np.arange(9)%3
    torch.manual_seed(9); teacher = LinearHead(5,3)
    old,h = train_ovr_head(teacher,x,y,a,g,3,'cpu',aux_mode=mode,epochs=3,
                          batch_size=7,aux_weight=weight,seed=73)
    new,j = train_head(teacher,x,y,a,g,3,'cpu',mode=mode,weight=weight,
                        epochs=3,batch_size=7,seed=73,progress=False)
    for key in old.state_dict():
        assert torch.equal(old.state_dict()[key],new.state_dict()[key])
    for i in range(3):
        for key in ('loss','id_loss','aux_loss'):
            assert h[i][key] == j[i][key]


def test_mean_sum_is_actual_36_class_sum():
    z = torch.randn(11,36,requires_grad=True)
    weight = next(w for n,_,w in HEAD_SPECS if n=='mean_sum')
    actual = weight*ovr_aux_loss(z,'mean')
    expected = .2*torch.nn.functional.softplus(z).sum(dim=1).mean()
    assert torch.allclose(actual,expected)
    assert torch.allclose(torch.autograd.grad(actual,z,retain_graph=True)[0],
                          torch.autograd.grad(expected,z)[0])


def test_decision_uses_teacher_class_not_expert_class():
    t = np.array([[2,0,0],[0,0,2]],dtype='float32')
    z = np.array([[0,3,-1],[-2,-3,-4]],dtype='float32')
    e = decision_evidence(t,z,.9)
    assert e['expert'].tolist() == [1,0]
    assert e['prediction'].tolist() == [0,-1]
    assert e['teacher_expert_disagree'].tolist() == [True,True]
    cut = float(e['score'][0])
    assert decision_evidence(t,z,cut)['accepted'][0]
    with pytest.raises(ValueError):
        decision_evidence(t,z,np.nan)


def load_runner():
    scripts = Path(__file__).resolve().parents[1]/'scripts'
    sys.path.insert(0,str(scripts))
    try:
        spec = importlib.util.spec_from_file_location('hardovr_control_runner_test',scripts/'run_hardovr_controls.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def test_complete_cpu_pipeline_and_resume(tmp_path,monkeypatch):
    m = load_runner()
    rng = np.random.default_rng(17)
    source = tmp_path/'source'; (source/'cache/id').mkdir(parents=True)
    output = tmp_path/'output'; output.mkdir()
    classes = ['a','b','c']
    def rows(role,n,ood=False):
        return [{'relative_path':f'{role}/{i}.jpg','label_idx':-1 if ood else i%3,
                 'label':f'u{i%2}' if ood else classes[i%3],'source_group':str(i//2)} for i in range(n)]
    def array(rr):
        return {'features':rng.normal(size=(len(rr),768)).astype('float32'),
                'paths':np.array([r['relative_path'] for r in rr]),
                'labels':np.array([r['label_idx'] for r in rr]),
                'names':np.array([r['label'] for r in rr])}
    er = {r:rows(r,12,r.startswith('ood_')) for r in m.EVAL_ROLES}
    for role,rr in er.items():
        path = source/'cache/id'/f'{role}.npz'
        m.npz_write(path,array(rr)); path.with_suffix('.sha256').write_text(m._file_sha256(path))
    tr = {'train_id':rows('train_id',18),'train_aux':rows('train_aux',10,True)}
    ta = {r:array(rr) for r,rr in tr.items()}
    monkeypatch.setattr(m,'SOURCE',source)
    monkeypatch.setattr(m,'frozen_features',lambda *a,**kw:dict(ta))
    actual_load = m.load_cache
    def audited_load(path,rr):
        if path.stem in ('test_id','ood_v23','ood_v24'):
            assert (output/'thresholds_before_test.json').exists()
            assert len(list(output.glob('seed*.pt'))) == 5
        return actual_load(path,rr)
    monkeypatch.setattr(m,'load_cache',audited_load)
    teacher = LinearHead(768,3)
    ck = {'classes':classes,'teacher_head':teacher.state_dict()}
    protocol = {'train_counts_full':{c:6 for c in classes},'head_seeds':[2026]}
    args = SimpleNamespace(seeds=[2026],batch_size=128,workers=0,bootstrap=100)
    m.run(output,protocol,ck,tr,er,args,device='cpu')
    original = (output/'metrics.json').read_bytes()
    result = json.loads(original)
    assert len(result['metrics']['v23']) == 9
    assert len(result['comparisons']['v24']) == 5
    assert (output/'evidence.csv').is_file()
    # Completed heads reused, not retrained on restart.
    monkeypatch.setattr(m,'train_head',lambda *a,**kw:pytest.fail('Unexpected retraining'))
    m.run(output,protocol,ck,tr,er,args,device='cpu')
    assert (output/'metrics.json').read_bytes() == original
    # Checksum failure must fail closed.
    (output/'seed2026_hard_020.sha256').write_text('bad')
    with pytest.raises(RuntimeError,match='checksum'):
        m.run(output,protocol,ck,tr,er,args,device='cpu')


def test_invalid_cache_rejected(tmp_path):
    m = load_runner()
    with pytest.raises(RuntimeError,match='cache'):
        m.load_cache(tmp_path/'missing.npz',[])
