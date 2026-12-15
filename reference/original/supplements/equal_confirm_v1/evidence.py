"""Descriptive audit of exact layer contributions, never physical attribution."""
import csv
import hashlib
import numpy as np
from run_xmix import write_csv, write_json


def summarize_evidence(folder):
    with (folder/'layer_evidence.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    groups={}
    for r in rows:
        if r['role']=='dev_threshold': continue
        accepted=r['accepted']=='True'
        if r['role']=='dev_ood':
            group='OOD_'+('accepted_error' if accepted else 'rejected_correct')
        elif r['role']=='dev_id':
            group='ID_'+('teacher_correct_' if r['teacher']==r['label'] else 'teacher_wrong_')+('accepted' if accepted else 'rejected')
        else: raise RuntimeError('Unexpected evidence role')
        groups.setdefault(group,[]).append(r)
    summaries,cases=[],[]
    for name,rr in sorted(groups.items()):
        summary=dict(group=name,n=len(rr),teacher_expert_agreement=float(np.mean([r['teacher']==r['expert'] for r in rr])))
        for key in [*[f'layer{i:02d}_logit_contribution' for i in range(1,13)],'bias','max_logit','reconstruction_error']:
            summary['mean_'+key]=float(np.mean([float(r[key]) for r in rr]))
        summaries.append(summary)
        # Fixed path-hash selection within every outcome group; no favorable-case picking.
        chosen=sorted(rr,key=lambda r:hashlib.sha256(('equal-confirm-case-v1:'+r['path']).encode()).digest())[:3]
        cases.extend(dict(outcome_group=name,**r) for r in chosen)
    write_csv(folder/'layer_summary.csv',summaries)
    write_csv(folder/'case_selection.csv',cases)
    write_json(folder/'interpretation_limits.json',dict(
        statistic='Signed layer contributions to a fixed winning expert logit, including bias',
        maximum_reconstruction_error=max(float(r['reconstruction_error']) for r in rows),
        case_rule='Up to 3 deterministic path-hash cases per ID/OOD outcome group; good and bad outcomes retained',
        note='Expert winner can differ from Teacher class. Attribution is computational, not causal or mineral-property evidence.'))
