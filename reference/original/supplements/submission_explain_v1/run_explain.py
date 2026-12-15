#!/usr/bin/env python
"""P3: auditable development paper figures, cases and conditional uncertainty."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import time
import numpy as np
import matplotlib
import sklearn
from PIL import ImageFile

from p3_inputs import (ExplainInputs,PROJECT,P1,P2A,P2B,SEEDS,FOLDS,ROLES,REFERENCES,
    read_csv,load_npz,read_json,write_json,freeze_json,sha,digest,write_csv,Progress,
    verify_artifacts,safe_child,packed_selection)
from p3_inputs import resolve_case_path
from analysis import (GROUPS,LAYERS,outcome,choose_cases,wilson,binary_metrics,
                      operating_curve,paired_bootstrap,convergence)
import plots

HERE=Path(__file__).resolve().parent
ROOT=PROJECT/'results/submission_explain_dev_v1'
SPEC=PROJECT/'specs/submission_closure_v2/P3_EXPLANATION.md'
ImageFile.LOAD_TRUNCATED_IMAGES=False


def population(seed,fold,item,arrays,records,inputs):
    result=[]
    for role in ('dev_id','dev_ood'):
        z=item['logits'][role]
        order=np.argsort(-z,axis=1,kind='stable')[:,:2]
        cut=item['metrics']['threshold']
        for i,r in enumerate(records[role]):
            accepted=bool(item['scores'][role][i]>=cut)
            pred=int(item['pred'][role][i])
            correct=pred==r['label_idx'] if role=='dev_id' else None
            expert,second=map(int,order[i])
            result.append(dict(teacher_seed=seed,fold=fold,role=role,path=r['relative_path'],
                label=r['label'],source_group=r['source_group'],teacher=inputs.classes[pred],
                expert=inputs.classes[expert],second_expert=inputs.classes[second],
                teacher_expert_agree=pred==expert,teacher_correct=correct,
                score=float(item['scores'][role][i]),threshold=cut,
                score_margin=float(item['scores'][role][i]-cut),max_logit=float(z[i,expert]),
                top2_logit_gap=float(z[i,expert]-z[i,second]),accepted=accepted,
                final_output=inputs.classes[pred] if accepted else 'unknown',
                outcome_group=outcome(role,correct,accepted)))
    return result


def risk_tables(seed,fold,item,arrays,inputs):
    cut=item['metrics']['threshold']
    ai=item['scores']['dev_id']>=cut;ao=item['scores']['dev_ood']>=cut
    pred=item['pred']['dev_id'];y=arrays['dev_id']['labels']
    id_rows,ood_rows=[],[]
    for i,name in enumerate(inputs.classes):
        mask=y==i;n=int(mask.sum());accepted=int(ai[mask].sum());good=int((ai[mask]&(pred[mask]==i)).sum())
        low,high=wilson(accepted,n)
        id_rows.append(dict(teacher_seed=seed,fold=fold,label=name,n=n,accepted=accepted,
            acceptance=accepted/n,acceptance_ci95_lower=low,acceptance_ci95_upper=high,
            correct_and_accepted=good/n,correct_accepted_n=good,
            closed_recall=float((pred[mask]==i).mean()),train_n=inputs.counts[name],
            group=item['metrics']['per_id'][name]['group']))
    for name in sorted(set(arrays['dev_ood']['names'])):
        mask=arrays['dev_ood']['names']==name;n=int(mask.sum());a=int(ao[mask].sum())
        lo,hi=wilson(a,n)
        ood_rows.append(dict(teacher_seed=seed,fold=fold,label=str(name),n=n,accepted=a,
            far=a/n,far_ci95_lower=lo,far_ci95_upper=hi,
            auroc=item['metrics']['per_ood'][str(name)]['auroc']))
    return id_rows,ood_rows


def disagreement(rows,seed,fold):
    result=[]
    for role in ('dev_id','dev_ood'):
        for agree in (False,True):
            rr=[r for r in rows if r['role']==role and r['teacher_expert_agree']==agree]
            n=len(rr);a=sum(r['accepted'] for r in rr)
            result.append(dict(teacher_seed=seed,fold=fold,role=role,teacher_expert_agreement=agree,n=n,
                accepted_n=a,acceptance=a/n if n else None,
                teacher_error_rate=sum(not r['teacher_correct'] for r in rr)/n if n and role=='dev_id' else None,
                accepted_ID_error_rate=sum(r['accepted'] and not r['teacher_correct'] for r in rr)/a if a and role=='dev_id' else None,
                OOD_false_acceptance=a/n if n and role=='dev_ood' else None,
                interpretation='conditional association, not causal attribution'))
    return result


def audit_evidence(inputs,seed,fold,item,arrays,pop):
    source=inputs.evidence_sources[(seed,fold)]
    old=read_csv(source/'layer_evidence.csv')
    indexes={role:{str(p):i for i,p in enumerate(arrays[role]['paths'])} for role in ROLES}
    lookup={r['path']:r for r in pop}
    valid=[];worst=0.;worst_current=0.
    for r in old:
        role=r['role'];path=r['path']
        if role not in ROLES or path not in indexes[role]:
            raise RuntimeError('Layer evidence outside current development cohort')
        i=indexes[role][path]
        terms=np.array([float(r[k]) for k in LAYERS])
        reconstructed=float(terms.sum()+float(r['bias']))
        error=abs(reconstructed-float(r['max_logit']))
        if error>1e-5 or abs(error-float(r['reconstruction_error']))>1e-12:
            raise RuntimeError('Layer contribution reconstruction exceeds absolute 1e-5')
        worst=max(worst,error)
        if (r['teacher']!=inputs.classes[int(item['pred'][role][i])]
                or r['label']!=str(arrays[role]['names'][i])
                or r['expert']!=inputs.classes[int(item['logits'][role][i].argmax())]
                or abs(float(r['score'])-item['scores'][role][i])>1e-12
                or abs(float(r['threshold'])-item['metrics']['threshold'])>1e-12):
            raise RuntimeError('Existing contribution/prediction provenance differs')
        current_error=abs(reconstructed-float(item['logits'][role][i].max()))
        if current_error>1e-5:
            raise RuntimeError('Layer contribution does not match current locked OvR logits')
        worst_current=max(worst_current,current_error)
        if role=='dev_threshold':continue
        primary=lookup[path]
        q=dict(**primary,**{k:float(r[k]) for k in LAYERS},bias=float(r['bias']),
            reconstructed_logit=reconstructed,reconstruction_error=error,
            current_logit_reconstruction_error=current_error,last_feature_norm=float(r['last_feature_norm']),
            evidence_source=str(source),evidence_scope='preselected sparse pool' if seed==2027 else 'complete development evidence')
        valid.append(q)
    if len({r['path'] for r in valid})!=len(valid):
        raise RuntimeError('Duplicated explanation images')
    audit=dict(teacher_seed=seed,fold=fold,source=str(source),all_evidence_rows=len(old),
        evaluation_evidence_rows=len(valid),population_rows=len(pop),
        max_abs_source_reconstruction_error=worst,max_abs_current_logit_reconstruction_error=worst_current,
        absolute_tolerance=1e-5,scope='existing fixed-expert logit decomposition; not pixel or mineral-property causality')
    return valid,audit


def checked_case_images(inputs,cases):
    result={};audit=[]
    for case in cases:
        row=inputs.lookup[case['path']]
        expected=inputs.expected_image_sha(row)
        path=resolve_case_path(PROJECT.parent/'dataset_v23',row,inputs.case_directory_roots)
        raw=path.read_bytes();h=hashlib.sha256(raw).hexdigest()
        if h!=expected or len(raw)!=row['bytes']:
            raise RuntimeError('Case image bytes changed: '+case['path'])
        result[case['path']]=raw
        audit.append(dict(path=case['path'],image_sha256=h,bytes=len(raw),manifest_role=row['role']))
    return result,audit


def paper_exports(inputs,out):
    files=dict(T2_classical_OE_raw=P2A/'main_comparison.csv',T2_classical_OE_two_seed=P2A/'two_seed_summary.csv',
        T3_loss_ablation_raw=P1[3407]/'two_seed_raw.csv',T3_loss_ablation_two_seed=P1[3407]/'two_seed_summary.csv',
        T3_loss_effects=P1[3407]/'two_seed_effect_summary.csv',T4_domain_system_raw=P2B/'main_comparison.csv',
        T4_domain_literal_supplement=P2B/'summary.csv',T4_domain_native_zero=P2B/'native_workpoints.csv')
    provenance=[]
    for name,path in files.items():
        rr=read_csv(path)
        write_csv(out/'tables'/f'{name}.csv',rr)
        provenance.append(dict(export=name,source=str(path),sha256=sha(path),rows=len(rr),
            evidence_level='development; existing scores, not final main table'))
    write_json(out/'tables/provenance.json',provenance)
    development=[dict(role='train_id',n=len(inputs.base.by_seed[2027].base.rows['train_id']),purpose='ID training'),
        dict(role='train_aux',n=len(inputs.rows['train_aux']),purpose='10-species auxiliary pool; holdout exclusions per fold'),
        dict(role='calibration_id',n=len(inputs.rows['calibration_id']),purpose='existing development split')]
    for fold in FOLDS:
        arrays,_=inputs.cohort(fold)
        development.extend(dict(role=fold+'_'+r,n=len(a['paths']),purpose='threshold only' if r=='dev_threshold' else 'development evaluation') for r,a in arrays.items())
    write_csv(out/'tables/T1_development_roles.csv',development)


def report(out,smoke,case_audits,budget):
    pending=[r for r in budget if r['id_loss_relative_drop_percent'] is not None and r['id_loss_relative_drop_percent']>=1.]
    write_json(out/'decision.json',dict(stage='P3 fixed development explanation and export',smoke=smoke,
        final_method_confirmed=False,historical_operating_gate_passed=False,final_test_read=False,
        neural_training=False,automatic_full_training=False,explanation_is_computational=True,
        human_mineralogical_case_review_complete=False,
        budget_diagnostic_flagged_cells=len(pending),convergence_guaranteed=False,
        next_step='SMOKE_ONLY' if smoke else 'REVIEW_P3_AND_PREPARE_MATCHED_25_50_BUDGET_DIAGNOSTIC_BEFORE_P4'))
    lines=['# P3：开发解释、风险和论文导出', '',
        '技术smoke：仅seed2027/fold1、100次bootstrap、每组最多1例；不称P3完整完成。' if smoke else
        '两个既有Teacher/LoRA种子×三个开发折；共享ID，不新增独立数据或训练。', '',
        '## 交付', '',
        '- tables/T1–T4：锁定开发数据与主对比/消融/领域原始表，不是最终测试主表。',
        '- tables/full_decisions.csv：评价ID/OOD的Teacher、专家/次高专家、分歧、阈值余量、最终输出。',
        '- tables/per_ID_risk.csv、per_OOD_risk.csv、ID_transitions.csv：逐类风险、单类Wilson区间和长尾代价。',
        '- tables/disagreement.csv：全量预测的分歧条件风险，不用稀疏解释池估计总体。',
        '- tables/binary_supplement.csv：OOD正类binary F1/AUPR及实际类别组成；AUPR不能跨组成直接比较。',
        '- tables/paired_conditional_intervals.csv：固定模型/阈值下、ID/OOD两侧分任务类别与文件名组的配对FAR/AUROC/F1区间。',
        '- figures/F1–F6：流程、预定四工作点曲线、逐类风险/代价、成功失败案例与12层贡献、ID损失、阈值余量分布。',
        '- cells/seed*/fold*/case_review.csv：预定六组、每组最多3例，真实地学属性与解释由导师填写。', '',
        '## 解释与统计边界', '',
        '层贡献精确到固定获胜专家的线性logit；sigmoid支持分数不是校准归属概率。Teacher仍负责输出具体类；专家分歧不自动换类别。',
        'seed2027只保留预定稀疏贡献，案例从该池按原有路径SHA、先不同标签再补足选择；不足组明确报告，不挑阈值最近或最好看的图片。',
        '全部图像的总体风险由完整预测计算。病例跨fold重复、ID共享、两个seed同图，均不计为新独立样本。',
        'Wilson只用于单类成功数/n，不套macro FAR、AUROC或F1。bootstrap按固定类别/文件名组抽样，不能解释为训练随机性、物理标本独立或多重比较校正。',
        '当前工作点保持ID95；90/92.5/97.5为预定描述曲线，不根据OOD结果重新选阈值。', '',
        '## 预算检查', '',
        f'审计{len(budget)}个25轮历史单元；其中{len(pending)}个末5轮ID损失均值相对前5轮下降至少1%。该事后诊断提示有限预算疑问，不是前瞻收敛判据。',
        '不同训练目标的loss绝对值不可作为模型优劣排名。25轮同预算比较仍成立，但不能写所有对照都充分收敛。',
        '后续应预先固定成组25/50轮对照、同时延长主候选和有关对照，再确定最终训练预算；不只给主方法加轮，不看最终OOD选轮数。', '',
        '## 尚需人工材料', '',
        '数据来源谱系与许可、36任务标签的地学本体映射、疑似近重复/标本独立性说明、案例可见属性的导师审阅。空白字段不代表已经完成评审。',
        'P1/P2开发对比已完成；最终评价未读取。旧ID/尾类保护失败和全部负结果仍保留。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(inputs,args,out,progress):
    cells=[(2027,'fold1')] if args.smoke else [(s,f) for s in SEEDS for f in FOLDS]
    all_pop,all_id,all_ood,all_delta,all_disagree,all_curves,all_ci,all_binary=[],[],[],[],[],[],[],[]
    budgets=[];histories={};case_audits=[]
    paper_exports(inputs,out)
    for (seed,fold,name),(history,source) in inputs.histories.items():
        if len(history)!=25 or history[-1]['optimizer_steps']!=8875:
            raise RuntimeError('Unexpected pinned training budget')
        record=dict(teacher_seed=seed,fold=fold,method=name,source=source,**convergence(history))
        budgets.append(record);histories[(seed,fold,name)]=history
    write_csv(out/'tables/convergence_budget.csv',budgets)
    for seed,fold in cells:
        folder=out/'cells'/f'seed{seed}'/fold
        arrays,records=inputs.cohort(fold)
        progress.update('load_fixed_predictions',teacher_seed=seed,fold=fold)
        methods={name:inputs.method(seed,fold,name,arrays) for name in ('equal_uniform',*REFERENCES)}
        candidate=methods['equal_uniform']
        pop=population(seed,fold,candidate,arrays,records,inputs)
        ir,oor=risk_tables(seed,fold,candidate,arrays,inputs)
        all_pop.extend(pop);all_id.extend(ir);all_ood.extend(oor)
        all_disagree.extend(disagreement(pop,seed,fold))
        last=methods['last_uniform'];equal_sum=methods['equal_sum']
        for r in ir:
            prev=last['metrics']['per_id'][r['label']]
            iy=inputs.classes.index(r['label']);mask=arrays['dev_id']['labels']==iy
            a=last['scores']['dev_id'][mask]>=last['metrics']['threshold']
            b=candidate['scores']['dev_id'][mask]>=candidate['metrics']['threshold']
            correct=candidate['pred']['dev_id'][mask]==iy
            all_delta.append(dict(teacher_seed=seed,fold=fold,label=r['label'],group=r['group'],n=r['n'],
                acceptance_delta=r['acceptance']-prev['acceptance'],
                correct_accepted_delta=r['correct_and_accepted']-prev['correct_and_accepted'],
                newly_rejected_correct=int((a&~b&correct).sum()),newly_rejected_wrong=int((a&~b&~correct).sum()),
                newly_accepted_correct=int((~a&b&correct).sum()),newly_accepted_wrong=int((~a&b&~correct).sum())))
        curve=operating_curve(methods,arrays['dev_ood']['names'])
        all_curves.extend(dict(teacher_seed=seed,fold=fold,**r) for r in curve)
        evidence,audit=audit_evidence(inputs,seed,fold,candidate,arrays,pop)
        write_json(folder/'explanation_audit.json',audit)
        write_csv(folder/'all_layer_evidence.csv',evidence)
        cases=choose_cases(evidence,1 if args.smoke else 3)
        group_audit=[]
        for group in GROUPS:
            group_audit.append(dict(teacher_seed=seed,fold=fold,outcome_group=group,
                population_n=sum(r['outcome_group']==group for r in pop),
                available_evidence_n=sum(r['outcome_group']==group for r in evidence),
                selected_n=sum(r['outcome_group']==group for r in cases)))
        case_audits.extend(group_audit)
        write_csv(folder/'case_review.csv',[dict(**r,visible_attributes_user_review='',mineralogical_interpretation_user_review='') for r in cases])
        images,checked=checked_case_images(inputs,cases)
        write_json(folder/'case_image_audit.json',checked)
        with progress.heartbeat('draw_case_evidence',teacher_seed=seed,fold=fold,cases=len(cases)):
            plots.case_panel(cases,images,out/'figures',seed,fold)
        del images
        with progress.heartbeat('conditional_intervals',teacher_seed=seed,fold=fold,repeats=100 if args.smoke else 2000):
            ci=paired_bootstrap(methods,arrays,records,inputs.classes,100 if args.smoke else 2000,2718,progress)
        all_ci.extend(dict(teacher_seed=seed,fold=fold,**r) for r in ci)
        for method in ('equal_uniform','last_uniform','equal_sum','equal_idonly','equal_uniform_only',
            'id_msp','id_maxlogit','id_energy','id_knn50','id_mahalanobis_lw','id_vim512','equal_oe050_msp','last_oe050_msp'):
            item=methods.get(method) or inputs.method(seed,fold,method,arrays)
            all_binary.append(dict(teacher_seed=seed,fold=fold,method=method,**binary_metrics(item['scores'],item['metrics']['threshold'])))
        progress.update('cell_complete',teacher_seed=seed,fold=fold,completed_cells=len(all_ci)//9,total_cells=len(cells))
    tables=dict(full_decisions=all_pop,per_ID_risk=all_id,per_OOD_risk=all_ood,
        ID_transitions=all_delta,disagreement=all_disagree,operating_curves=all_curves,
        paired_conditional_intervals=all_ci,binary_supplement=all_binary,case_pool_audit=case_audits)
    for name,rows in tables.items():write_csv(out/'tables'/f'{name}.csv',rows)
    with progress.heartbeat('draw_summary_figures'):
        plots.pipeline(out/'figures')
        plots.operating_curves(all_curves,out/'figures',cells)
        plots.class_risk(all_ood,all_delta,out/'figures')
        plots.loss_curves(histories,out/'figures',cells)
        plots.margin_distributions(all_pop,out/'figures',cells)
    report(out,args.smoke,case_audits,budgets)
    return dict(cells=len(cells),population_rows=len(all_pop),interval_rows=len(all_ci),
        selected_cases=sum(r['selected_n'] for r in case_audits),history_cells=len(budgets))


def verify_result(out):
    p=read_json(out/'protocol.json')
    if out.name!=('smoke_' if p['smoke'] else '')+digest(p)[:16]:
        raise RuntimeError('P3 protocol identity changed')
    for rel,h in {**p['ancestor_sources'],**p['sources']}.items():
        if sha(safe_child(PROJECT,rel))!=h:raise RuntimeError('P3 source changed: '+rel)
    for path,h in p['origins'].items():
        if sha(Path(path))!=h:raise RuntimeError('P3 origin changed: '+path)
    c=read_json(out/'COMPLETE.json');verify_artifacts(out,c)
    print('VERIFIED',out,'artifacts=',len(c['artifacts']),flush=True)


def status(verify=False):
    found=False
    for pointer in ('LATEST_SMOKE.json','LATEST_RUN.json'):
        if not (ROOT/pointer).exists():continue
        found=True;info=read_json(ROOT/pointer);out=safe_child(ROOT,Path(info['output']).name)
        print(pointer,info,flush=True)
        for name in ('progress.json','FAILED.json','decision.json'):
            if (out/name).exists():print(name,(out/name).read_text(),flush=True)
        if (out/'COMPLETE.json').exists():
            if verify:verify_result(out)
            else:print('COMPLETE',read_json(out/'COMPLETE.json')['seconds'],'seconds',flush=True)
        elif verify:raise RuntimeError('P3 run incomplete')
    if not found:print('No P3 run yet.',flush=True)
    if (ROOT/'preflight/progress.json').exists():print('preflight',(ROOT/'preflight/progress.json').read_text(),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    for name in ('status','verify','smoke','check-only'):mode.add_argument('--'+name,action='store_true')
    args=ap.parse_args()
    if args.status or args.verify:status(args.verify);return
    ROOT.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(PROJECT).free<1_000_000_000:raise RuntimeError('Need 1GB reserve')
    with (ROOT/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight=Progress(ROOT/'preflight')
        with preflight.heartbeat('verify_P1_P2_development_sources'):
            inputs=ExplainInputs()
        if args.check_only:
            for seed in SEEDS:
                for fold in FOLDS:
                    arrays,rows=inputs.cohort(fold)
                    item=inputs.method(seed,fold,'equal_uniform',arrays)
                    audit_evidence(inputs,seed,fold,item,arrays,population(seed,fold,item,arrays,rows,inputs))
            preflight.update('check_complete',status='complete');print('CHECK OK',flush=True);return
        files=[*sorted(HERE.glob('*.py')),SPEC,PROJECT/'scripts/run_p3_explain.sh']
        protocol=dict(version='submission-explain-dev-v1',smoke=args.smoke,
            sources={str(p.relative_to(PROJECT)):sha(p) for p in files},ancestor_sources=inputs.locked_sources,
            origins=inputs.origins,seeds=list(SEEDS),folds=list(FOLDS),case_directory_roots=inputs.case_directory_roots,
            comparison_references=list(REFERENCES),bootstrap_repeats=100 if args.smoke else 2000,
            bootstrap_seed=2718,bootstrap_units='paired, class-stratified filename groups on ID and OOD',
            case_namespace='equal-confirm-case-v1:',case_rule='label-diverse first, then path SHA; up to 3/group',
            case_budget_per_group=1 if args.smoke else 3,reconstruction_absolute_tolerance=1e-5,
            working_points=[.9,.925,.95,.975],deployment_target=.95,
            neural_training=False,final_test_read=False,automatic_full_training=False,
            versions=dict(numpy=np.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__))
        token=digest(protocol);out=ROOT/(('smoke_' if args.smoke else '')+token[:16]);out.mkdir(exist_ok=True)
        freeze_json(out/'protocol.json',protocol)
        write_json(ROOT/('LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        preflight.update('preflight_complete',status='complete',output=str(out))
        if (out/'COMPLETE.json').exists():verify_result(out);return
        began=time.monotonic();progress=Progress(out)
        try:
            counts=run(inputs,args,out,progress)
            with progress.heartbeat('verify_sources_and_paper_outputs'):
                inputs.verify_unchanged()
                for rel,h in protocol['sources'].items():
                    if sha(PROJECT/rel)!=h:raise RuntimeError('P3 source changed during execution')
                if (out/'FAILED.json').exists():(out/'FAILED.json').rename(out/f'RESOLVED_FAILURE_{time.time_ns()}.json')
                files=[p for p in out.rglob('*') if p.is_file() and p.name not in ('COMPLETE.json','progress.json') and not p.name.endswith('.partial')]
                write_json(out/'COMPLETE.json',dict(status='smoke_complete' if args.smoke else 'p3_development_export_complete',
                    seconds=time.monotonic()-began,**counts,neural_training=False,final_test_read=False,
                    artifacts={str(p.relative_to(out)):sha(p) for p in files}))
            progress.update('complete',status='complete',output=str(out),seconds=time.monotonic()-began)
            print('RESULT',out/'REPORT.md',flush=True)
        except BaseException as exc:
            write_json(out/'FAILED.json',dict(type=type(exc).__name__,message=str(exc),time=time.time()))
            progress.update('failed',status='failed',error=str(exc));raise


if __name__=='__main__':main()
