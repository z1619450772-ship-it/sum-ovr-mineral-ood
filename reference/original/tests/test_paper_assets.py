"""Independent paper-export oracles; no GPU, images, or training required."""
import importlib.util
from pathlib import Path
import csv
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, roc_curve
from mineral_ftof.submission_eval import oscr_v2

spec=importlib.util.spec_from_file_location('paper_asset_utils',Path(__file__).resolve().parents[1]/'paper/tools/asset_utils.py')
u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)


@pytest.mark.parametrize('seed',[0,7,33])
def test_independent_metric_oracles_with_ties(seed):
    rng=np.random.default_rng(seed)
    a,b=rng.integers(0,10,73),rng.integers(0,10,51)
    y,p,op=rng.integers(0,3,73),rng.integers(0,3,73),rng.integers(0,3,51)
    names=np.array(['u'+str(i%2) for i in range(51)])
    m,cm=u.independently_measure(a,b,y,p,op,names,4,3)
    assert m['micro_auroc']==pytest.approx(roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],np.r_[a,b]))
    assert m['oscr_v2']==pytest.approx(oscr_v2(a,y,p,b))
    true=np.r_[y,np.full(len(b),3)];pred=np.r_[np.where(a>=4,p,3),np.where(b>=4,op,3)]
    assert np.array_equal(cm,confusion_matrix(true,pred,labels=np.arange(4)))
    assert m['macro_f1_k1']==pytest.approx(f1_score(true,pred,average='macro'))
    fpr,tpr,_=roc_curve(np.r_[np.ones(len(b)),np.zeros(len(a))],np.r_[-b,-a],drop_intermediate=False)
    assert m['fpr_id_at_ood95']==fpr[np.flatnonzero(tpr>=.95)[0]]
    assert m['binary_f1_ood_positive']==pytest.approx(f1_score(true==3,pred==3))
    x,c=u.oscr_points(a,b,y==p)
    assert np.trapz(c,x)==pytest.approx(m['oscr_v2'])


def test_perfect_reverse_and_all_ties():
    assert u.pair_auc([3,4],[1,2])==1
    assert u.pair_auc([1,2],[3,4])==0
    assert u.pair_auc([1,1],[1,1])==.5
    assert u.pair_auc([1,1],[1,1],[1,0])==.25
    assert u.fpr95_order([1,1],[1,1])==1


def test_single_seed_sd_is_not_zero_and_csv_roundtrip(tmp_path):
    assert u.mean_sd([.5])['sample_sd'] is None
    assert u.mean_sd([.5,.7])['sample_sd']==pytest.approx(np.std([.5,.7],ddof=1))
    p=tmp_path/'rows.csv';u.csv_write(p,[{'label':'刚玉','value':.123456789},{'label':'石英','value':.987654321,'extra':1}])
    with p.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert rows[0]['label']=='刚玉' and float(rows[0]['value'])==.123456789
    assert rows[0]['extra']==''


def test_invalid_confusion_and_empty_inputs():
    with pytest.raises(ValueError):u.confusion([0],[-1],3)
    with pytest.raises(ValueError):u.mean_sd([])
    with pytest.raises(ValueError):u.pair_auc([], [1])
