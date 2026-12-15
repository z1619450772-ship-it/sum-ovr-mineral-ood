"""Same-protocol metrics and tables, retaining all positive and negative results."""
import math
import statistics
import numpy as np
from append_spec import (ROLES,SCENARIOS,MAIN,METRICS,ARMS,DISPLAY,method_name,
    validate_new_rows,configuration)
from baseline_run import write_csv
from mineral_ftof.submission_eval import evaluate,fpr_at_95,paired_group_far_ci


def flatten(m):
    m=dict(m)
    m['tail_acceptance']=m['id_groups_macro']['tail']['acceptance']
    m['tail_correct_accepted']=m['id_groups_macro']['tail']['correct_and_accepted']
    return {k:m[k] for k in METRICS}


def wilson(k,n):
    if n<=0:raise ValueError('Wilson interval requires a positive count')
    z=1.959963984540054;p=k/n;scale=1+z*z/n
    mid=(p+z*z/(2*n))/scale
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return max(0.,mid-half),min(1.,mid+half)


def summarize_new(rt,out,results,cuts,arrays,rows,masks,classes,counts,smoke,oldcuts=None,progress=None):
    records=[];per_class=[];effects=[];intervals=[]
    for seed,queries in results.items():
        for scenario in SCENARIOS:
            selected=masks if scenario!='original' else {r:np.ones(len(rows[r]),bool) for r in ROLES}
            aa={r:{k:v[selected[r]] for k,v in arrays[r].items()} for r in ROLES}
            pred={r:queries[r]['prediction'][selected[r]] for r in ROLES}
            for arm in ARMS:
                for kind in arm.scores:
                    name=method_name(arm.name,kind)
                    score={r:queries[r][name][selected[r]] for r in ROLES}
                    cut=cuts[str(seed)][name]['strict_ID95' if scenario=='strict_ID_recalibrated' else 'original_ID95']
                    m=evaluate(score,pred,aa,classes,counts,cut,'ood_test')
                    m['macro_far_at_id95_roc']=float(np.mean([fpr_at_95(score['test_id'],
                        score['ood_test'][aa['ood_test']['names']==n]) for n in np.unique(aa['ood_test']['names'])]))
                    tag=dict(teacher_seed=seed,method=name,scenario=scenario,
                        classifier='original DINO Teacher',workpoint='Threshold-ID empirical ID95',
                        comparison_group='Aux10 frozen-feature strong baseline',
                        implementation_scope='frozen-feature adaptation, not full end-to-end reproduction')
                    rec=dict(**tag,threshold=cut,threshold_n=len(score['threshold_id']),
                        test_id_n=len(score['test_id']),test_ood_n=len(score['ood_test']),**flatten(m))
                    records.append(rec)
                    folder=out/f'seed{seed}'/'metrics'/scenario/name
                    rt.write_json(folder/'metrics.json',dict(**rec,per_id=m['per_id'],per_ood=m['per_ood'],
                        id_groups_macro=m['id_groups_macro'],technical_smoke_only=smoke))
                    for label,v in m['per_ood'].items():
                        lo,hi=wilson(v['accepted'],v['n'])
                        per_class.append(dict(**tag,role='ood_test',label=label,**v,wilson95_low=lo,wilson95_high=hi))
                    for label,v in m['per_id'].items():
                        lo,hi=wilson(round(v['acceptance']*v['n']),v['n'])
                        per_class.append(dict(**tag,role='test_id',label=label,**v,wilson95_low=lo,wilson95_high=hi))
            if progress:progress.update('appended_metric_matrix',teacher_seed=seed,scenario=scenario,
                new_rows_done=len(records),new_rows_total=configuration(smoke)['new_score_rows'])
        if not smoke:
            original={r:queries[r]['original_main_scores'] for r in ROLES}
            main_cut=oldcuts[str(seed)][MAIN]['original_ID95']
            ac=original['ood_test']>=main_cut
            groups=np.array([r['source_group'] for r in rows['ood_test']])
            for arm in ARMS:
                # Exactly four primary new detectors, not every score variant.
                kind='energy' if arm.family=='energy' else 'binary';name=method_name(arm.name,kind)
                ar=queries['ood_test'][name]>=cuts[str(seed)][name]['original_ID95']
                if progress:progress.update('conditional_paired_FAR_interval',teacher_seed=seed,baseline=name,repeats=2000)
                intervals.append(dict(teacher_seed=seed,reference=name,candidate=MAIN,
                    interpretation='positive means baseline FAR minus original main FAR',
                    **paired_group_far_ci(ar,ac,arrays['ood_test']['names'],groups,repeats=2000,seed=2718)))
    validate_new_rows(records,smoke)
    write_csv(out/'new_per_seed_metrics.csv',records)
    write_csv(out/'new_per_class_metrics.csv',per_class)
    rt.write_json(out/'conditional_far_ci.json',intervals)
    return records


def normalized_old_rows(raw):
    result=[]
    for row in raw:
        q=dict(row);q['teacher_seed']=int(q['teacher_seed'])
        for k in (*METRICS,'threshold'):
            if k in q:q[k]=float(q[k]) if q[k] not in ('',None) else None
        for k in ('threshold_n','test_id_n','test_ood_n'):
            if k in q:q[k]=int(q[k])
        q['comparison_group']=('original cross-backbone domain system' if q['teacher_seed']==2026 else
            'original proposed method' if q['method']==MAIN else 'original baseline or ablation')
        q['result_origin']='unchanged original frozen metrics'
        result.append(q)
    return result


def aggregate(rows):
    result=[]
    for scenario,method in sorted({(r['scenario'],r['method']) for r in rows}):
        rr=[r for r in rows if (r['scenario'],r['method'])==(scenario,method)]
        if len({r['teacher_seed'] for r in rr})!=len(rr):raise RuntimeError('Duplicated seed/method/scenario')
        q=dict(scenario=scenario,method=method,teacher_seeds=len(rr),comparison_group=rr[0]['comparison_group'])
        for k in METRICS:
            vals=[r[k] for r in rr]
            valid=all(v is not None for v in vals)
            q[k+'_mean']=statistics.mean(vals) if valid else None
            q[k+'_sd']=statistics.stdev(vals) if valid and len(vals)>1 else None
        result.append(q)
    return result


def display(name):
    if name==MAIN:return 'Sum-OvR (original frozen)'
    for a in ARMS:
        for score in a.scores:
            if method_name(a.name,score)==name:
                return DISPLAY[a.name]+(' + prior normalization' if score.endswith('_prior_norm') else '')
    return name


def write_reports(rt,out,new_rows,old_rows,smoke):
    old=[] if smoke else normalized_old_rows(old_rows)
    if not smoke and len(old)!=114:raise RuntimeError('Expected the unchanged114-row original table')
    for row in new_rows:row['result_origin']='new all-Aux10 fixed50 head'
    joint=old+new_rows;cfg=configuration(smoke)
    if len(joint)!=cfg['combined_rows']:raise RuntimeError('Wrong joined table size')
    if not smoke and set(r['method'] for r in old)&set(r['method'] for r in new_rows):
        raise RuntimeError('New method name collides with an old row')
    summary=aggregate(joint)
    write_csv(out/'combined_per_seed_metrics.csv',joint)
    write_csv(out/'combined_summary.csv',summary)
    write_csv(out/'new_summary.csv',aggregate(new_rows))
    effects=[]
    if not smoke:
        mains={(r['teacher_seed'],r['scenario']):r for r in old if r['method']==MAIN}
        for row in new_rows:
            main=mains[(row['teacher_seed'],row['scenario'])]
            effects.append(dict(teacher_seed=row['teacher_seed'],scenario=row['scenario'],reference=row['method'],
                candidate=MAIN,**{k+'_main_minus_baseline':main[k]-row[k]
                    if main[k] is not None and row[k] is not None else None for k in METRICS}))
        write_csv(out/'paired_effects_vs_original_main.csv',effects)
    primary={method_name(a.name,'energy' if a.family=='energy' else 'binary') for a in ARMS}
    table=[r for r in summary if r['scenario']=='original' and r['method'] in
           primary|{MAIN,'equal_oe_uni100_msp','equal_oe_uni100_energy','id_energy','id_maxlogit'}]
    write_csv(out/'tables/strong_primary_original.csv',table)
    write_csv(out/'tables/all_original.csv',[r for r in summary if r['scenario']=='original'])
    def fmt(r,k):
        mean,sd=r[k+'_mean'],r[k+'_sd']
        if mean is None:return '—'
        return f'{100*mean:.3f}'+(f' ± {100*sd:.3f}' if sd is not None else '')
    lines=['# 全10类辅助池：强基线正式追加对比','',
        '技术smoke：只用开发小子集和已曝光辅助类，所有数字不作性能证据。' if smoke else
        '在已冻结v23协议下追加四种强基线；原114行结果直接引用冻结数值，不重训/重评原主方法。历史测试接触已存在，不称首次盲测。',
        '新增方法均为冻结特征适配；相同DINO Teacher、12层等权表示、全部10类Aux、50轮、共同命名器。',
        '全部预设原始分数和先验归一化敏感性保留，不按正式结果选参数/种子/阈值，也不剔除超过主方法的对照。',
        'FAR为冻结ID校准工作点的未知宏误收；ID误拒@OOD95和ROC匹配ID95宏FAR分开列示。',
        '两个Teacher均值/SD仅描述训练随机性；Wilson仅用于逐类计数；配对FAR区间是固定模型/阈值/当前类别的文件名组条件区间，不是标本或训练总体CI。']
    for scenario in SCENARIOS:
        lines += ['',f'## {scenario}（%）','',
            '|方法|宏FAR↓|宏AUROC↑|ID误拒@OOD95↓|37类宏F1↑|OSCR↑|ID接受|尾类正确接受|匹配ID95宏FAR↓|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        chosen=[r for r in summary if r['scenario']==scenario and (r['method'] in primary|{MAIN,'equal_oe_uni100_msp','equal_oe_uni100_energy'})]
        chosen.sort(key=lambda r:(r['method']!=MAIN,r['method']))
        for r in chosen:
            lines.append('|'+display(r['method'])+'|'+'|'.join(fmt(r,k) for k in
                ('macro_far','macro_auroc','fpr_id_at_ood95','macro_f1_k1','oscr_v2',
                 'id_acceptance','tail_correct_accepted','macro_far_at_id95_roc'))+'|')
    lines += ['','完整经典/领域/消融及全部新分数在combined_summary.csv；原始与严格筛查情形不择优替代。',
        '新OOD分数只在全部模型与阈值锁定且写入独立追加访问记录后计算。既有正式消耗锁、模型、分数和阈值均不改写。',
        '若新基线更强，按实际结果改论文结论；本入口不自动改稿或替换主模型。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    rt.write_json(out/'decision.json',dict(technical_smoke=smoke,new_rows=len(new_rows),joined_rows=len(joint),
        original_main_changed=False,automatically_selected=False,automatically_retrained=False,
        next_step='Review locked added results and ID costs; update manuscript honestly, no test-driven resweep.'))
