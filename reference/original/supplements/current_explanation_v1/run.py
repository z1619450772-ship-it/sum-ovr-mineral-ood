#!/usr/bin/env python3
"""Current-head explanations from immutable caches; no training/backbone forward."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import fcntl
import re
import shutil
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/'paper/tools/alignment_v1'))
import align as a
sys.path.insert(0,str(PROJECT/'supplements/weight_sensitivity_v1'))
from weight_runtime import runtime
sys.path.insert(0,str(PROJECT/'supplements/matched_ablation_v1'))
import matched_spec as m
from evidence import GROUPS,LAYERS,choose_cases,wilson,contributions,population,checked_image,dhash
import figures

ROOT=PROJECT/'results/current_explanation_dev_v1'
PARENT=a.PARENTS['matched'][0]
CACHES={2027:PROJECT/'results/equal_backbone_dev_v1/654ca95a3c45e567',
        3407:PROJECT/'results/xmix_dev_v1/5711d4190350fda3'}
ROLES=('calibration_id','train_aux')
FLAGS=dict(final_test_read=False,v24_read=False,neural_training=False,image_forward=False,
           formal_checkpoint_selected=False,formal_test_authorized=False)


def log(message,**values):
    print(time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),message,
          ' '.join(f'{k}={v}' for k,v in values.items()),flush=True)


def validate_shard(q,d,rows,seed,role,token,hashes,expected_indices=None):
    n=len(rows)
    if (d['run_hash']!=token or d['role']!=role or d['rows_sha256']!=a.digest(rows)
            or d['stop']-d['start']!=n or d['dtype']!='float32'):
        raise RuntimeError('Layer-cache provenance changed')
    if not np.array_equal(q['paths'],[r['relative_path'] for r in rows]):
        raise RuntimeError('Layer-cache path order changed')
    if not np.array_equal(q['image_sha256'],hashes):raise RuntimeError('Layer/image SHA inventory differs')
    if seed==2027:
        ix=q['evidence_indices']
        if (d['teacher_seed']!=seed or not np.array_equal(ix,d['evidence_indices'])
                or not np.array_equal(ix,expected_indices)):
            raise RuntimeError('Sparse evidence selection changed')
    elif seed==3407:ix=np.arange(n)
    else:raise ValueError('Unexpected Teacher')
    u,r=q['unit'],q['norm']
    if (u.shape!=(len(ix),12,768) or r.shape!=(len(ix),) or u.dtype!=np.float32
            or r.dtype!=np.float32 or not np.isfinite(u).all() or not np.isfinite(r).all()
            or np.any(r<=0) or not np.allclose(np.linalg.norm(u,axis=2),1.,atol=2e-6,rtol=0)):
        raise RuntimeError('Invalid layer units/norms')
    if seed==2027:
        from xmix_method import mix
        if len(ix) and not np.array_equal(mix(u,np.ones(12)/12,r),q['equal'][ix]):
            raise RuntimeError('Sparse representation is not bitwise reconstructible')
    return ix


def cached_inventory(inp):
    rows=inp.by_seed[2027].base.rows;hashes=inp.by_seed[2027].old_image_hashes()
    return [dict(path=r['relative_path'],role=role,label=r['label'],source_group=r['source_group'],
                 bytes=int(r['bytes']),image_sha256=str(h))
            for role in ('train_id',*ROLES) for r,h in zip(rows[role],hashes[role],strict=True)]


def get_inputs():
    rt=runtime();inp=rt.BaselineInputs();_,complete=a.verify_parent('matched')
    classes,counts,manifest=a.manifest_context()
    if classes!=inp.classes or counts!=inp.counts:raise RuntimeError('Class inventory differs')
    rows=inp.by_seed[2027].base.rows;inventory=cached_inventory(inp)
    if any(not re.fullmatch('[0-9a-f]{64}',r['image_sha256']) for r in inventory):raise RuntimeError('Invalid SHA inventory')
    sha_by_path={r['path']:r['image_sha256'] for r in inventory}
    raw_by_path={r['relative_path']:r for role in ROLES for r in rows[role]}
    data_root=PROJECT.parent/'dataset_v23'
    directories={str(Path(*Path(p).parts[:2])) for p in raw_by_path}
    pinned={s:str((data_root/s).resolve(strict=True)) for s in sorted(directories)}
    origins=dict(inp.origin_hashes);origins[str(PARENT/'COMPLETE.json')]=a.sha(PARENT/'COMPLETE.json')
    shards={}
    for seed,root in CACHES.items():
        token=a.digest(a.read_json(root/'protocol.json'))
        if root.name!=token[:16]:raise RuntimeError('Cache protocol identity differs')
        for name in ('protocol.json','COMPLETE.json'):origins[str(root/name)]=a.sha(root/name)
        for role in ROLES:
            shards[seed,role]=[]
            for start in range(0,len(rows[role]),512):
                p=root/'cache'/role/f'{start:07d}.npz'
                for f in (p,p.with_suffix('.json'),p.with_suffix('.sha256')):origins[str(f)]=a.sha(f)
                if p.with_suffix('.sha256').read_text().strip()!=origins[str(p)]:raise RuntimeError('Layer sidecar mismatch')
                shards[seed,role].append((p,token))
    heads={}
    for seed in m.SEEDS:
        for fold in m.FOLDS:
            ref=m.reference(seed,fold,m.MAIN);p=ref['checkpoint'];ck=rt.load_torch(p)
            m.validate_checkpoint(ck,ref,m.MAIN,seed,rt.tensor_digest(inp.by_seed[seed].base.ck['teacher_head']))
            audit=a.read_json(PARENT/f'seed{seed}'/fold/m.MAIN.name/'replay_audit.json')
            if audit['checkpoint']!=str(p) or audit['sha256']!=a.sha(p):raise RuntimeError('Main checkpoint differs from replay')
            heads[seed,fold]=(ck['state']['linear.weight'].numpy(),ck['state']['linear.bias'].numpy())
            for f in (p,p.with_suffix('.sha256')):origins[str(f)]=a.sha(f)
    files=[*HERE.glob('*.py'),HERE/'SPEC.md',PROJECT/'scripts/run_current_explanation.sh',
           PROJECT/'paper/tools/alignment_v1/align.py']
    files.extend(Path(v.__file__) for v in list(sys.modules.values())
                 if getattr(v,'__file__',None) and str(v.__file__).endswith('.py')
                 and Path(v.__file__).resolve().is_relative_to(PROJECT))
    sources={**inp.locked_sources,**{str(p.relative_to(PROJECT)):a.sha(p) for p in set(files)}}
    return dict(rt=rt,inp=inp,complete=complete,classes=classes,counts=counts,manifest=manifest,
                rows=rows,inventory=inventory,sha_by_path=sha_by_path,raw_by_path=raw_by_path,
                data_root=data_root,pinned=pinned,origins=origins,shards=shards,heads=heads,sources=sources)


def load_cells(x):
    cells={};replays=[]
    for seed in m.SEEDS:
        for fold in m.FOLDS:
            home=PARENT/f'seed{seed}'/fold/m.MAIN.name
            q=a.load_pack(PARENT,home/'dev_scores.npz',x['complete'])
            arrays,scores,preds=a.pack_arrays(q,x['manifest'],'ovr_scores')
            metrics,deltas=a.replay_metrics(arrays,scores,preds,x['classes'],x['counts'],a.read_json(home/'ovr/metrics.json'))
            for role in ('dev_id','dev_ood'):
                if not np.array_equal(q[role+'_labels'],arrays[role]['labels']):raise RuntimeError('Packed labels differ')
                stable=1/(1+np.exp(-np.clip(q[role+'_logits'].astype(np.float64).max(1),-700,700)))
                if np.max(np.abs(stable-scores[role]))>3e-6:raise RuntimeError('Logit/score mismatch')
            rr=population(seed,fold,q,metrics,x['classes'])
            cells[seed,fold]=dict(rows=rr,lookup={r['path']:r for r in rr},evidence=[])
            replays.append(dict(teacher_seed=seed,fold=fold,max_abs_delta=max(abs(v) for v in deltas.values() if v is not None)))
    return cells,replays


def layer_evidence(x,cells):
    from compact_cache import evidence_indices
    audits=[]
    for seed in m.SEEDS:
        for role in ROLES:
            allrows=x['rows'][role];chosen=evidence_indices(allrows,role) if seed==2027 else None
            for p,token in x['shards'][seed,role]:
                if a.sha(p)!=x['origins'][str(p)]:raise RuntimeError('Cache changed during computation')
                d=a.read_json(p.with_suffix('.json'));start=int(p.stem);stop=min(start+512,len(allrows))
                if d['start']!=start or d['stop']!=stop:raise RuntimeError('Shard range differs')
                rr=allrows[start:stop]
                ix0=chosen[(chosen>=start)&(chosen<stop)]-start if seed==2027 else None
                with np.load(p,allow_pickle=False) as f:q={k:f[k] for k in f.files}
                ix=validate_shard(q,d,rr,seed,role,token,[x['sha_by_path'][r['relative_path']] for r in rr],ix0)
                paths=q['paths'][ix];checked=0;maximum=0.
                for fold in m.FOLDS:
                    cell=cells[seed,fold];hit=[(j,cell['lookup'][str(path)]) for j,path in enumerate(paths) if str(path) in cell['lookup']]
                    if not hit:continue
                    j=np.array([i for i,r in hit]);rows=[r for i,r in hit]
                    w,b=x['heads'][seed,fold]
                    terms,z=contributions(q['unit'][j],q['norm'][j],w,b,[r['expert_index'] for r in rows])
                    error=np.abs(z-np.array([r['max_logit'] for r in rows]));maximum=max(maximum,float(error.max()))
                    if error.max()>1e-5:raise RuntimeError(f'Current-head reconstruction failed: {seed}/{fold}/{p.name}: {error.max()}')
                    for k,r in enumerate(rows):
                        cell['evidence'].append({**r,**dict(zip(LAYERS,map(float,terms[k]),strict=True)),
                            'last_CLS_norm':float(q['norm'][j[k]]),'bias':float(b[r['expert_index']]),
                            'reconstructed_logit':float(z[k]),'reconstruction_error':float(error[k]),
                            'image_sha256':x['sha_by_path'][r['path']]})
                    checked+=len(rows)
                audits.append(dict(teacher_seed=seed,role=role,shard=str(p),cached_rows=len(rr),
                                   cached_layer_rows=len(ix),evaluation_evidence_rows=checked,max_abs_reconstruction_error=maximum))
            log('LAYER CACHE VERIFIED',seed=seed,role=role,shards=len(x['shards'][seed,role]))
    for cell in cells.values():
        if len({r['path'] for r in cell['evidence']})!=len(cell['evidence']):raise RuntimeError('Duplicate layer evidence')
    return audits


def stats(cells):
    risks=[];disagreements=[];coverage=[];selected=[]
    for (seed,fold),cell in cells.items():
        rr=cell['rows'];chosen=choose_cases(cell['evidence']);selected.extend(chosen)
        for group in GROUPS:
            coverage.append(dict(teacher_seed=seed,fold=fold,outcome_group=group,
                full_population=sum(r['outcome_group']==group for r in rr),
                layer_evidence_pool=sum(r['outcome_group']==group for r in cell['evidence']),
                selected_cases=sum(r['outcome_group']==group for r in chosen),
                pool_scope='preselected_sparse_layers' if seed==2027 else 'full_development_layers'))
        for role in ('dev_id','dev_ood'):
            group=[r for r in rr if r['role']==role]
            for label in sorted({r['label'] for r in group}):
                subset=[r for r in group if r['label']==label];n=len(subset)
                measures={'acceptance':sum(r['accepted'] for r in subset)}
                if role=='dev_id':measures.update(correct_and_accepted=sum(r['accepted'] and r['teacher_correct'] for r in subset))
                for measure,k in measures.items():
                    lo,hi=wilson(k,n)
                    risks.append(dict(teacher_seed=seed,fold=fold,role=role,label=label,measure=measure,
                        successes=k,n=n,rate=k/n,wilson95_low=lo,wilson95_high=hi,
                        ci_scope='descriptive_image_count; not specimen/seed uncertainty'))
            for agree in (False,True):
                subset=[r for r in group if r['teacher_expert_agree']==agree];n=len(subset)
                accepted=sum(r['accepted'] for r in subset)
                errors=sum(r['accepted'] and not r['teacher_correct'] for r in subset) if role=='dev_id' else None
                disagreements.append(dict(teacher_seed=seed,fold=fold,role=role,teacher_expert_agree=agree,
                    n=n,accepted=accepted,acceptance=accepted/n if n else None,
                    accepted_ID_errors=errors,accepted_ID_error_rate=errors/accepted if errors is not None and accepted else None))
    return risks,disagreements,coverage,selected


def write_table(path,rows,fields):
    if rows:a.write_csv(path,rows)
    else:
        with path.open('w',encoding='utf-8',newline='') as f:csv.writer(f).writerow(fields)


def data_audit(x,out):
    inv=x['inventory'];by_hash=defaultdict(list);by_group=defaultdict(list)
    for r in inv:by_hash[r['image_sha256']].append(r);by_group[r['source_group']].append(r)
    duplicates=[dict(image_sha256=h,n=len(rr),roles='|'.join(sorted({r['role'] for r in rr})),
                     labels='|'.join(sorted({r['label'] for r in rr})),paths='|'.join(r['path'] for r in rr))
                for h,rr in sorted(by_hash.items()) if len(rr)>1]
    overlap=[dict(source_group=g,n=len(rr),roles='|'.join(sorted({r['role'] for r in rr})),
                  labels='|'.join(sorted({r['label'] for r in rr}))) for g,rr in sorted(by_group.items()) if len({r['role'] for r in rr})>1]
    write_table(out/'cached_byte_duplicates.csv',duplicates,['image_sha256','n','roles','labels','paths'])
    write_table(out/'filename_group_role_overlap.csv',overlap,['source_group','n','roles','labels'])
    counts=Counter((r['role'],r['label']) for r in x['manifest'].values())
    a.write_csv(out/'manifest_role_class_counts.csv',[dict(role=role,label=label,n=n) for (role,label),n in sorted(counts.items())])
    labels=sorted({r['label'] for r in x['manifest'].values()})
    review=[dict(task_label=label,roles='|'.join(sorted({role for role,l in counts if l==label})),
                 manifest_n=sum(n for (role,l),n in counts.items() if l==label),
                 proposed_canonical_name='',ontology_level='',synonyms_or_variants='',possible_ID_OOD_relation='',
                 source_collection='',source_URL='',license_or_permission='',specimen_identity_available='',
                 label_evidence='',reviewer='',review_status='pending') for label in labels]
    a.write_csv(out/'class_ontology_source_review_template.csv',review)
    norm=defaultdict(list)
    for label in labels:norm[re.sub('[^a-z0-9]','',label.lower())].append(label)
    collisions=[dict(normalized_string=k,task_labels='|'.join(v)) for k,v in norm.items() if len(v)>1]
    write_table(out/'name_string_collision_candidates.csv',collisions,['normalized_string','task_labels'])
    summary=dict(cached_inventory_rows=len(inv),cached_inventory_sha256=a.digest(inv),
                 unique_cached_byte_hashes=len(by_hash),duplicate_byte_groups=len(duplicates),
                 cross_role_byte_duplicate_groups=sum(len({r['role'] for r in rr})>1 for rr in by_hash.values()),
                 cross_label_byte_duplicate_groups=sum(len({r['label'] for r in rr})>1 for rr in by_hash.values()),
                 filename_groups_spanning_roles=len(overlap),manifest_task_labels=len(labels),
                 string_collision_candidates=len(collisions),live_all_images_rehashed=False,formal_metadata_only=True,
                 v24_audited=False,extension_aux15_aux20_audited=False,full_corpus_near_duplicate_audit_complete=False,
                 physical_specimen_audit_complete=False,ontology_review_complete=False,licensing_review_complete=False)
    a.write_json(out/'DATA_AUDIT.json',summary)
    return summary


def verify_inputs(protocol):
    for rel,h in protocol['source_hashes'].items():
        if a.sha(a.inside(PROJECT,rel))!=h:raise RuntimeError('Changed exporter/helper: '+rel)
    for p,h in protocol['origins'].items():
        if a.sha(p)!=h:raise RuntimeError('Changed pinned input: '+p)
    for rel,p in protocol['pinned_image_directories'].items():
        if str((PROJECT.parent/'dataset_v23'/rel).resolve())!=p:raise RuntimeError('Pinned mineral directory changed')
    if a.sha(a.MANIFEST)!=a.MANIFEST_SHA:raise RuntimeError('Manifest changed')


def verify_output(out):
    p,c=a.read_json(out/'protocol.json'),a.read_json(out/'COMPLETE.json')
    if out.name!=a.digest(p)[:16] or a.sha(out/'protocol.json')!=c['protocol_sha256']:raise RuntimeError('Protocol identity differs')
    for record in (p,c):
        if any(record.get(k,False) for k in FLAGS):raise RuntimeError('Forbidden operation flag')
    verify_inputs(p);a.verify_parent('matched')
    for rel,h in c['artifacts'].items():
        if a.sha(a.inside(out,rel))!=h:raise RuntimeError('Output changed: '+rel)
    return c


def working_copies(out):
    target=PROJECT/'paper/reviews/current_method_20261118';target.mkdir(parents=True,exist_ok=True)
    for name in ('case_review_template.csv','class_ontology_source_review_template.csv'):
        dest=target/name.replace('_template','')
        if not dest.exists():shutil.copyfile(out/name,dest)
        else:log('PRESERVED HUMAN REVIEW',path=dest)
    return target


def build(x,out):
    cells,replays=load_cells(x);log('SCORE REPLAY PASSED',cells=len(cells))
    audits=layer_evidence(x,cells);risks,disagreements,coverage,selected=stats(cells)
    full=[r for cell in cells.values() for r in cell['rows']]
    evidence=[r for cell in cells.values() for r in cell['evidence']]
    if len(full)!=72118:raise RuntimeError('Unexpected full prediction population')
    a.write_csv(out/'full_decisions.csv',full);a.write_csv(out/'layer_evidence.csv',evidence)
    for name,rr in [('score_replay_audit',replays),('layer_cache_audit',audits),('per_class_count_intervals',risks),
                    ('teacher_expert_disagreement',disagreements),('case_selection_coverage',coverage),('selected_cases',selected)]:
        a.write_csv(out/(name+'.csv'),rr)
    images={};image_info=[];hashes={}
    for r in selected:
        path=r['path']
        if path in images:continue
        raw,size=checked_image(x['data_root'],x['raw_by_path'][path],x['pinned'],x['sha_by_path'][path])
        images[path]=raw;hashes[path]=dhash(raw)
        image_info.append(dict(path=path,image_sha256=x['sha_by_path'][path],width=size[0],height=size[1],
                               live_case_bytes_verified=True,permission_to_publish='pending'))
    a.write_csv(out/'case_image_checks.csv',image_info)
    near=[];paths=sorted(images)
    for i,p in enumerate(paths):
        for q in paths[i+1:]:
            d=(hashes[p]^hashes[q]).bit_count()
            if d<=4:near.append(dict(path_a=p,path_b=q,dhash_distance=d,status='candidate_only; manual review required'))
    write_table(out/'case_only_near_duplicate_candidates.csv',near,['path_a','path_b','dhash_distance','status'])
    review=[{k:r[k] for k in ('teacher_seed','fold','path','label','teacher','expert','final_output','outcome_group')}
            |dict(visible_attributes='',geological_interpretation='',image_label_confidence='',
                  plausible_lookalike_ID='',layer_evidence_interpretation='',reviewer='',review_status='pending') for r in selected]
    a.write_csv(out/'case_review_template.csv',review)
    audit=data_audit(x,out)
    figdir=out/'figures';figdir.mkdir(exist_ok=True);figures.pipeline(figdir)
    figures.aggregate_figures(a.read_csv(PARENT/'per_class_risk.csv'),a.read_csv(PARENT/'operating_curves.csv'),figdir)
    for seed,fold in cells:
        chosen=[r for r in selected if r['teacher_seed']==seed and r['fold']==fold]
        figures.case_panel(chosen,images,figdir,seed,fold,
            'preselected sparse layer-evidence pool' if seed==2027 else 'complete development layer-evidence pool')
        log('CASE PANEL EXPORTED',seed=seed,fold=fold,cases=len(chosen))
    maximum=max(r['reconstruction_error'] for r in evidence)
    summary=dict(full_decision_rows=len(full),layer_evidence_rows=len(evidence),case_slots=len(selected),
                 distinct_case_images=len(images),case_near_duplicate_candidates=len(near),
                 max_abs_reconstruction_error=maximum,max_abs_score_replay_delta=max(r['max_abs_delta'] for r in replays),
                 automatic_explanation_exports_complete=True,human_geological_review_complete=False,
                 full_corpus_near_duplicate_audit_complete=False,physical_specimen_audit_complete=False,
                 ontology_review_complete=False,licensing_review_complete=False)
    a.write_json(out/'EXPLANATION_STATUS.json',{**summary,**FLAGS})
    write_report(out,summary,audit)
    return summary


def write_report(out,s,audit):
    lines=['# 当前主方法解释与审阅准备报告（2026-11-18）','',
        '使用历史8轮 ID-only Teacher、equal12、absolute=0.2/uniform=1.0、阶段B50轮的现有开发模型。没有训练、新神经网络前向、改阈值或正式测试评分。',
        '', '## 1. 计算核验与覆盖','',
        f"10个 seed×fold 条件的全量开发决策共 **{s['full_decision_rows']:,}** 行；这是重复ID跨fold的决策数，不是独立图片或独立训练重复数。风险统计使用全部预测，不使用案例子集估计总体效果。",
        f"已有层证据可核验 **{s['layer_evidence_rows']:,}** 行；当前头的固定获胜专家 logit 重构最大绝对误差 **{s['max_abs_reconstruction_error']:.9g}**（预设容差1e-5）。指标回放最大差 **{s['max_abs_score_replay_delta']:.3g}**。",
        'seed2027是每标签/ID分区最多8张的预先固定稀疏层池；seed3407有完整开发层缓存。不能把稀疏池贡献分布与全量贡献分布直接比较。',
        '', '## 2. 方法解释与失败案例','',
        '对当前缓存获胜专家c，C_l=(末层CLS范数/12)·w_c^T u_l，sum_l C_l+b_c 重构其logit。正负柱表示该专家的计算贡献；不表示该层独有语义、像素定位、矿物物性或因果作用。',
        '检测取36专家最大sigmoid；接受后输出原Teacher类别，即使获胜专家与Teacher不同也不改类别。teacher_expert_disagreement.csv只描述分歧，不据此新增拒识规则。',
        f"按路径SHA固定规则从每个可用层池的六类成功/失败结果各选最多3例，共 **{s['case_slots']}** 个案例槽、**{s['distinct_case_images']}** 张不同图片；各组全量/层池大小和选中数见case_selection_coverage.csv。缺组不补造案例。",
        '图片均与历史SHA及manifest字节长度核对并严格解码。仅供内部地学审阅；是否能公开需确认许可。',
        '', '## 3. 数据审计现状','',
        f"复核开发角色已有字节SHA库存 **{audit['cached_inventory_rows']:,}** 行，字节重复组 **{audit['duplicate_byte_groups']}**，跨角色 **{audit['cross_role_byte_duplicate_groups']}**，跨标签 **{audit['cross_label_byte_duplicate_groups']}**；不是重新哈希所有当前原图，不覆盖正式测试图像或v24。",
        f"跨角色文件名组 **{audit['filename_groups_spanning_roles']}**；source_group不等于真实标本。字符串规范化冲突候选 **{audit['string_collision_candidates']}**；零字符串冲突不表示矿物同义词、变种或族关系已无问题。",
        f"只对选中图片做固定dHash距离<=4筛查，候选 **{s['case_near_duplicate_candidates']}** 对；可能漏检或误报，不是全语料近重复审计。",
        '', '## 4. 图表和统计边界','',
        'F1：当前结构；F2：预先固定覆盖率下的开发风险曲线；F3a：逐OOD类两Teacher均值/样本SD；F3b：相对sum-only的逐ID类正确接受代价；F4：六类结果的真实图片与精确分数分解。PDF/SVG为矢量图表，案例含原始位图。',
        'Wilson95%区间仅描述单seed/fold/类别的图片计数比例，不用于macro AUROC/F1，不是标本级或seed不确定性。共享ID/辅助物种的10格不能视为10个独立重复。',
        '', '## 5. 下一步和未完成事项','',
        '1. 人工填写paper/reviews/current_method_20261118工作副本：地学案例、标签本体、图片来源/许可、真实标本信息。没有证据的字段保留pending；锁定产物中的模板不可编辑。',
        '2. 完整协议须另行固定全语料近重复/标本审计方案；本轮case-only筛查不能代替它。发现跨角色或本体问题须记录影响，再决定修订和必要重跑。',
        '3. 开发配置已固定；正式checkpoint/全Aux训练、正式Threshold-ID/Test-ID/Test-OOD对比清单、访问历史和v24定位须另行冻结后执行，不能把开发分数改名为最终结果。',
        '4. 本次只完成自动解释导出和审核准备，不宣称人工地学解释、许可、本体、标本、全量近重复或投稿实验闭环已完成。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(mode):
    if mode=='verify':
        out=Path(a.read_json(ROOT/'LATEST_RUN.json')['output']);verify_output(out);log('VERIFIED',output=out);return
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('PREFLIGHT; CPU cache reuse only')
        x=get_inputs();log('INPUTS PINNED',cache_shards=sum(map(len,x['shards'].values())))
        protocol=dict(version='current-explanation-v1',mode='full',manifest_sha256=a.MANIFEST_SHA,
                      current_head=dict(epochs=50,absolute=.2,uniform=1.,feature_route='equal12'),
                      source_hashes=x['sources'],origins=x['origins'],pinned_image_directories=x['pinned'],
                      image_inventory_sha256=a.digest(x['inventory']),case_rule='equal-confirm-case-v1; 3/group; label-diversity first',
                      reconstruction_atol=1e-5,near_duplicate_scope='selected cases only; dHash<=4',**FLAGS)
        out=ROOT/a.digest(protocol)[:16];out.mkdir(exist_ok=True)
        if (out/'COMPLETE.json').exists():
            verify_output(out);working_copies(out);a.write_json(ROOT/'LATEST_RUN.json',dict(output=str(out)));log('ALREADY COMPLETE',output=out);return
        a.write_json(out/'protocol.json',protocol)
        try:
            result=build(x,out);verify_inputs(protocol);x['inp'].verify_unchanged();a.verify_parent('matched')
            if a.digest(cached_inventory(x['inp']))!=protocol['image_inventory_sha256']:raise RuntimeError('Cached byte inventory changed')
            artifacts={str(p.relative_to(out)):a.sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('COMPLETE.json','FAILED.json')}
            a.write_json(out/'COMPLETE.json',dict(status='current_model_automatic_explanation_exports_complete',
                protocol_sha256=a.sha(out/'protocol.json'),**FLAGS,**result,artifacts=artifacts))
            a.write_json(ROOT/'LATEST_RUN.json',dict(output=str(out)));verify_output(out)
            reviews=working_copies(out);log('COMPLETE',output=out,human_review_directory=reviews)
        except BaseException as exc:
            a.write_json(out/'FAILED.json',dict(error=repr(exc),**FLAGS));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','verify'),nargs='?',default='run')
    run(p.parse_args().mode)
