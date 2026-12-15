"""Same-scope metrics and uncertainty; never choose a method from results."""
import math
import statistics as st
import numpy as np
from mineral_ftof.submission_eval import evaluate,fpr_at_95,paired_group_far_ci
from policy import ROLES,SCENARIOS,DINO_METHODS,DOMAIN,NATIVE,validate_rows
from context import write_csv,write_json

MAIN='equal_complete_uni100'
METRICS=('macro_far','micro_far','worst_class_far','macro_auroc','micro_auroc','fpr_id_at_ood95',
         'macro_f1_k1','oscr_v2','threshold_id_acceptance','id_acceptance','tail_acceptance','tail_correct_accepted',
         'id_accuracy','id_macro_recall','id_macro_correct_accepted','accepted_id_error','macro_far_at_id95_roc','far_ood_at_id95_roc')


def wilson(k,n):
    z=1.959963984540054;p=k/n;scale=1+z*z/n
    center=(p+z*z/(2*n))/scale;w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return max(0.,center-w),min(1.,center+w)


def threshold_for(cuts,scenario,method):
    if method in NATIVE:return float(np.nextafter(0.,np.inf))
    return cuts[method]['strict_ID95' if scenario=='strict_ID_recalibrated' else 'original_ID95']


def summarize(ctx,out,results,thresholds,progress):
    rows=[];per=[];effects=[];ci=[];identities={r:ctx.arrays(r) for r in ROLES}
    for seed in (2027,3407,2026):
        methods=DINO_METHODS if seed!=2026 else DOMAIN+NATIVE
        queries=results[seed]
        for scenario in SCENARIOS:
            masks=ctx.masks if scenario!='original' else {r:np.ones(len(ctx.rows[r]),dtype=bool) for r in ROLES}
            arrays={r:{k:v[masks[r]] for k,v in identities[r].items()} for r in ROLES}
            predictions={r:queries[r]['prediction'][masks[r]] for r in ROLES}
            for method in methods:
                source=method.removesuffix('_native');scores={r:queries[r][source][masks[r]] for r in ROLES}
                cut=threshold_for(thresholds[str(seed)],scenario,method)
                m=evaluate(scores,predictions,arrays,ctx.classes,ctx.counts,cut,'ood_test')
                m['macro_far_at_id95_roc']=float(np.mean([fpr_at_95(scores['test_id'],scores['ood_test'][arrays['ood_test']['names']==n]) for n in np.unique(arrays['ood_test']['names'])]))
                m['tail_acceptance']=m['id_groups_macro']['tail']['acceptance'];m['tail_correct_accepted']=m['id_groups_macro']['tail']['correct_and_accepted']
                base=dict(teacher_seed=seed,method=method,scenario=scenario,
                    classifier='ResNet native' if seed==2026 else 'original DINO Teacher',
                    workpoint='native_strict_positive' if method in NATIVE else 'Threshold-ID empirical ID95')
                rows.append(dict(**base,threshold=cut,threshold_n=len(scores['threshold_id']),test_id_n=len(scores['test_id']),
                                 test_ood_n=len(scores['ood_test']),**{k:m[k] for k in METRICS}))
                for label,v in m['per_ood'].items():
                    lo,hi=wilson(v['accepted'],v['n']);per.append(dict(**base,role='ood_test',label=label,**v,wilson95_low=lo,wilson95_high=hi))
                for label,v in m['per_id'].items():
                    lo,hi=wilson(round(v['acceptance']*v['n']),v['n']);per.append(dict(**base,role='test_id',label=label,**v,wilson95_low=lo,wilson95_high=hi))
            progress.update('evaluate_matrix',teacher_seed=seed,scenario=scenario,rows_done=len(rows),rows_total=114)
        if seed!=2026:
            b=queries['ood_test'];groups=np.array([r['source_group'] for r in ctx.rows['ood_test']]);cuts=thresholds[str(seed)]
            ac=b[MAIN]>=cuts[MAIN]['original_ID95']
            for ref in ('id_energy','equal_oe_uni100_msp','equal_sum'):
                ar=b[ref]>=cuts[ref]['original_ID95']
                ci.append(dict(seed=seed,reference=ref,method=MAIN,**paired_group_far_ci(ar,ac,identities['ood_test']['names'],groups)))
    validate_rows(rows);write_csv(out/'per_seed_metrics.csv',rows);write_csv(out/'per_class_metrics.csv',per)
    summary=[]
    for scenario in SCENARIOS:
        for method in DINO_METHODS+DOMAIN+NATIVE:
            rr=[r for r in rows if r['method']==method and r['scenario']==scenario]
            q=dict(method=method,scenario=scenario,teacher_seeds=len(rr),classifier=rr[0]['classifier'],workpoint=rr[0]['workpoint'])
            for key in METRICS:
                vals=[r[key] for r in rr if r[key] is not None]
                q[key+'_mean']=st.mean(vals) if len(vals)==len(rr) else None
                q[key+'_sd']=st.stdev(vals) if len(vals)==len(rr) and len(vals)>1 else None
            summary.append(q)
    lookup={(r['teacher_seed'],r['scenario']):r for r in rows if r['method']==MAIN}
    for r in rows:
        if r['method']==MAIN or r['teacher_seed']==2026:continue
        ref=lookup[r['teacher_seed'],r['scenario']]
        effects.append(dict(teacher_seed=r['teacher_seed'],scenario=r['scenario'],reference=r['method'],
            **{k+'_main_minus_reference':ref[k]-r[k] if ref[k] is not None and r[k] is not None else None for k in METRICS}))
    write_csv(out/'summary.csv',summary);write_csv(out/'paired_effects.csv',effects);write_json(out/'conditional_far_ci.json',ci)
    lines=['# 等权 Sum-OvR：冻结后统一评价','',
        '技术试跑：仅开发样本，未知类已用于训练；下列数值不作性能证据。' if ctx.mode=='smoke' else
        '本表为当前方法按冻结配置在 v23 的完整正式评价；v23早有历史访问，不能称新盲测。不含v24。',
        '开发FAR/AUROC不与本表直接比较。原始母表与数据质量敏感性都保留；不据结果选模型、种子或阈值。',
        'pHash是候选筛查，不是确诊重复；未验证地学本体、标本、许可。只有Goethite/2121.jpg例外沿用容忍截断读取。',
        'FPR95为OOD检出率95%时ID误拒；K+1 F1为37类宏F1；OSCR按汇总ID/OOD计算。',
        '±仅表示两个Teacher的样本标准差；领域ResNet单seed无SD。条件FAR区间按固定模型、阈值与分类别文件名组计算，不是标本级或训练置信区间。']
    def fmt(r,k):
        v=r[k+'_mean'];sd=r[k+'_sd']
        if v is None:return '—'
        return f'{100*v:.3f}'+(f' ± {100*sd:.3f}' if sd is not None else '')
    for scenario in SCENARIOS:
        lines+=['',f'## {scenario}']
        for title,methods in [('同DINO Teacher',DINO_METHODS),('跨骨干领域系统（含诊断）',DOMAIN+NATIVE)]:
            lines+=['',f'### {title}（%）','',
                    '|方法|FAR↓|AUROC↑|FPR95↓|K+1 F1↑|OSCR↑|ID接受↑|尾类正确接受↑|',
                    '|---|---:|---:|---:|---:|---:|---:|---:|']
            for r in summary:
                if r['scenario']==scenario and r['method'] in methods:
                    lines.append('|'+r['method']+'|'+'|'.join(fmt(r,k) for k in ('macro_far','macro_auroc','fpr_id_at_ood95','macro_f1_k1','oscr_v2','id_acceptance','tail_correct_accepted'))+'|')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
