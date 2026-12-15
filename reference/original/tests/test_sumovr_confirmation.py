import copy
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from mineral_ftof.models import LinearHead
from mineral_ftof.sumovr_eval import fit_scorers, score_features, fit_thresholds, HEAD_SPECS
from mineral_ftof.ovr import ovr_score


def script(name):
    directory=Path(__file__).resolve().parents[1]/'scripts'
    sys.path.insert(0,str(directory))
    try: return importlib.import_module(name)
    finally: sys.path.remove(str(directory))


def test_teacher_loop_matches_historical():
    old=script('run_ovr_formal'); new=script('sumovr_training')
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__(); self.q_a=nn.Linear(5,5)
        def forward(self,x): return self.q_a(x)
    torch.manual_seed(52)
    a=Tiny(); b=copy.deepcopy(a); h=LinearHead(5,3); j=copy.deepcopy(h)
    data=[(torch.randn(5),i%3,'label','path') for i in range(18)]
    # Temporary locations are provided by pytest's tempfile fixture below.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        out=Path(d); (out/'a').mkdir(); (out/'b').mkdir()
        kwargs=dict(epochs=2,lora_lr=.0002,head_lr=.001,batch_size=6,workers=0,warmup_epochs=1,amp=False,seed=3407)
        ra=old.train_id_lora(a,h,data,data,torch.ones(3),3,'cpu',out/'a',**kwargs)
        rb=new.train_id_lora_progress(b,j,data,data,torch.ones(3),3,'cpu',out/'b',**kwargs)
    assert ra==rb
    for k in a.state_dict(): assert torch.equal(a.state_dict()[k],b.state_dict()[k])
    for k in h.state_dict(): assert torch.equal(h.state_dict()[k],j.state_dict()[k])


def synthetic():
    rng=np.random.default_rng(8); torch.manual_seed(8)
    teacher=LinearHead(8,3)
    heads={n:LinearHead(8,3).state_dict() for n,_,_ in HEAD_SPECS}
    memory=rng.normal(size=(72,8)).astype('float32')
    return rng,teacher,heads,memory


def test_scores_primary_and_fixed_thresholds():
    rng,t,heads,memory=synthetic()
    f=fit_scorers(t.state_dict(),heads,memory,np.arange(72)%3,'cpu')
    x=rng.normal(size=(12,8)).astype('float32')
    scores,pred,tv,z=score_features(f,x)
    assert len(scores)==11
    assert np.array_equal(scores['sum_ovr'],ovr_score(z))
    cuts=fit_thresholds(scores)
    assert all(np.isfinite(list(cuts.values())))
    score_features(f,x+10)
    assert cuts==fit_thresholds(scores)
    assert np.array_equal(pred,tv.argmax(axis=1))


def test_evaluation_export_and_aggregate(tmp_path,monkeypatch):
    m=script('run_sumovr_confirmation')
    rng,t,heads,memory=synthetic()
    classes=['a','b','c']
    rows={}; arrays={}
    for role in m.ROLES:
        ood=role.startswith('ood_')
        rr=[{'relative_path':f'{role}/{i}.jpg','label_idx':-1 if ood else i%3,
             'label':f'u{i%2}' if ood else classes[i%3],'source_group':str(i//2)} for i in range(12)]
        rows[role]=rr
        arrays[role]={'features':rng.normal(size=(12,8)).astype('float32'),
            'labels':np.array([r['label_idx'] for r in rr]),'names':np.array([r['label'] for r in rr]),
            'paths':np.array([r['relative_path'] for r in rr])}
    out=tmp_path/'seed3407'; out.mkdir()
    def extract(kind,ck,rs,*args):
        if any(r!='threshold_id' for r in rs): assert (out/'thresholds_before_test.json').is_file()
        return {r:arrays[r] for r in rs}
    monkeypatch.setattr(m,'frozen_features',extract)
    ck={'classes':classes,'teacher_head':t.state_dict(),'backbone_trainable':{},
        'config':{'lora_rank':16,'lora_alpha':16.,'lora_dropout':.05}}
    protocol={'data_audit':{'train_counts_full':{c:24 for c in classes},'base_weight_sha256':'test'}}
    m.evaluate_seed(3407,out,protocol,ck,heads,{'features':memory,'labels':np.arange(72)%3},rows,
                    SimpleNamespace(bootstrap=100),'cpu')
    result=json.loads((out/'metrics.json').read_text())
    assert len(result['metrics']['v23'])==11
    package=m.load_checked(out/'sumovr.pt')
    assert package['method']=='sum_ovr'
    for key in heads['sum_ovr']: assert torch.equal(package['expert_head'][key],heads['sum_ovr'][key])
    m.json_write(out/'COMPLETE.json',{'metrics_sha256':m._file_sha256(out/'metrics.json')})
    m.aggregate(tmp_path)
    agg=json.loads((tmp_path/'aggregate.json').read_text())
    assert not agg['confirmation_complete']
    assert agg['statistics']['confirmation_only']['v23']['sum_ovr']['macro_far']['sample_sd'] is None
    assert len((out/'evidence.csv').read_text().splitlines())==37


def test_checked_checkpoint_corruption(tmp_path):
    m=script('run_sumovr_confirmation'); p=tmp_path/'model.pt'
    m.save_checked(p,{'x':torch.ones(2)})
    assert m.load_checked(p)['x'].sum()==2
    p.with_suffix('.sha256').write_text('wrong')
    with pytest.raises(RuntimeError,match='checksum'): m.load_checked(p)


def test_inference_rejects_hard_package():
    p=script('predict_sumovr')
    with pytest.raises(ValueError,match='Sum-OvR'):
        p.predict({'version':'sumovr-inference-v1','method':'hard_020'},'unused','cpu')
