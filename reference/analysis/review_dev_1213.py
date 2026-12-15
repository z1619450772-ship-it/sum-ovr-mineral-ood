"""CPU-only retrospective analysis of the matched developmental arms. No holdout score input."""
import numpy as np, csv, hashlib
from pathlib import Path
base=Path(__file__).resolve().parents[3]
dest=base/'论文/正文/2/学术修订_20261213'
dest.mkdir(exist_ok=True)
root=base/'mineral_ftof/results/matched_ablation_dev_v1/11a97e145d3662e6'
arms=['equal_idonly','equal_uniform_only_uni100','equal_sum','equal_complete_uni100']
rows=[]
curves=[]
def write(f,data):
    with (dest/(f+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,list(data[0])); w.writeheader();w.writerows(data)
def auc(i,o):
    v=np.sort(o)
    return ((v.searchsorted(i)+v.searchsorted(i,side='right'))/(2*len(o))).mean()
for seed in (2027,3407):
    for fold in range(1,6):
        reference={}
        for idx,arm in enumerate(arms):
            f=root/f'seed{seed}'/f'fold{fold}'/arm/'dev_scores.npz'
            assert hashlib.sha256(f.read_bytes()).hexdigest()==f.with_suffix('.sha256').read_text().strip()
            with np.load(f,allow_pickle=False) as a:
                dat={}
                for role in ['dev_threshold','dev_id','dev_ood']:
                    z=a[role+'_logits'].astype(float)
                    pred=a[role+'_prediction']
                    assert z.shape==(len(pred),36) and np.isfinite(z).all() and pred.min()>=0 and pred.max()<36
                    for key in ('_paths','_names','_prediction'):
                        x=a[role+key]
                        assert np.array_equal(reference.setdefault(role+key,x),x)
                    s=a[role+'_ovr_scores']
                    assert np.max(np.abs(s-1/(1+np.exp(-z.max(1)))))<1e-6
                    dat[role]=[s,1/(1+np.exp(-z[np.arange(len(pred)),pred]))]
                assert len(dat['dev_id'][0])==2914 and len(dat['dev_threshold'][0])==2784
                assert set(a['dev_threshold_paths']).isdisjoint(a['dev_id_paths'])
                names=a['dev_ood_names']
                masks=[names==n for n in np.unique(names)]
                assert len(masks)==2
                def macro(t):return np.mean([np.mean(t[mask]) for mask in masks])
                for which in range(2 if idx==3 else 1):
                    th,ids,ood=[v[which] for v in dat.values()]
                    t=np.quantile(th,.05)
                    tt=np.sort(ids)[int(np.floor(.05*len(ids)))]
                    rows.append(dict(seed=seed,fold=fold,method=arm if not which else 'candidate',threshold=t,
                        accept=(ids>=t).mean(),FAR=macro(ood>=t),AUROC=np.mean([auc(ids,ood[m]) for m in masks]),
                        aligned95=macro(ood>=tt),level=macro(z.mean(1)),peak=macro(z.max(1)-z.mean(1)),max_logit=macro(z.max(1))))
                    if which==0:
                        for j,m in enumerate(masks):
                            for q in np.arange(1,100)/100:
                                curves.append(dict(arm=idx,seed=seed,fold=fold,label=names[m][0],q=q,
                                    level=np.quantile(z.mean(1)[m],q),peak=np.quantile((z.max(1)-z.mean(1))[m],q),
                                    maximum=np.quantile(ood[m],q),id_support=np.quantile(ids,q)))
summary=[]
for arm in arms+['candidate']:
    subset=[r for r in rows if r['method']==arm]
    summary.append(dict(arm=arm,**{k:np.mean([r[k] for r in subset]) for k in list(rows[0])[4:]}))
    print(summary[-1])
for r in csv.DictReader((root/'all_folds_descriptive.csv').open(encoding='utf-8-sig')):
    if r['method'] in arms:
        x=summary[arms.index(r['method'])]
        for a,b in [('FAR','macro_far_mean'),('AUROC','macro_auroc_mean'),('accept','id_acceptance_mean'),('aligned95','macro_far_at_id95_roc_mean')]:
            assert abs(x[a]-float(r[b]))<1e-6,(a,x[a],r[b])
write('开发集诊断_各折',rows)
write('开发集诊断_汇总',summary)
write('开发集诊断_分位数',curves)
for k in ['FAR','AUROC','aligned95','level','peak','max_logit']:
    vec=lambda j:np.array([r[k] for r in rows if r['method']==(arms+['candidate'])[j]])
    print(k,'full<abs',sum(vec(3)<vec(2)),'full<candidate',sum(vec(3)<vec(4)))

