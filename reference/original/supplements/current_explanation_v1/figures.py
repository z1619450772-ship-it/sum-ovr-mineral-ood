"""Scientific vector/raster figure exports from actual records and original images."""
from pathlib import Path
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from PIL import Image
from evidence import GROUPS,LAYERS


def save(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','svg','png'):fig.savefig(path.with_suffix('.'+ext),dpi=130,bbox_inches='tight')
    plt.close(fig)


def pipeline(folder):
    fig,ax=plt.subplots(figsize=(12,4.7));ax.set(xlim=(0,12),ylim=(0,5));ax.axis('off')
    def box(x,y,w,h,label):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04',facecolor='#edf3f7',edgecolor='#345'))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=9)
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,color='#345'))
    box(.1,2,1.1,1,'Mineral\nimage');box(1.6,1.7,2.5,1.6,'DINOv2-B/14 + ID LoRA\nFrozen during Stage B\n12 CLS layers / shared LN')
    box(4.7,3.1,2.7,1,'Last CLS / original Teacher\n36-class argmax')
    box(4.7,1.2,2.7,1.3,'Unit-normalize each layer\nEqual mean x last CLS norm\nOne 36-output linear OvR')
    box(8,1.6,3.6,1.6,'max sigmoid >= ID-only cut?\nAccept: original Teacher class\nReject: unknown')
    arrow((1.2,2.5),(1.6,2.5));arrow((4.1,2.9),(4.7,3.6));arrow((4.1,2.2),(4.7,1.9))
    arrow((7.4,3.6),(9.5,3.2));arrow((7.4,1.9),(8,2.1))
    ax.text(.1,.48,'Stage A: ID-only, 8-epoch budget. Stage B: 50 epochs; ID OvR + 0.2 absolute suppression + 1.0 uniform supervision.',fontsize=9)
    ax.text(.1,.15,'Development evidence only. Layer contributions explain a fixed expert logit, not image regions or mineral-property causality.',fontsize=9)
    save(fig,folder/'F1_current_pipeline')


def case_panel(cases,images,folder,seed,fold,scope):
    columns=max([sum(r['outcome_group']==g for r in cases) for g in GROUPS]+[1])
    fig=plt.figure(figsize=(5.4*columns,17));grid=fig.add_gridspec(6,columns*2,width_ratios=[1,1.4]*columns,wspace=.4,hspace=.8)
    for gi,group in enumerate(GROUPS):
        rr=[r for r in cases if r['outcome_group']==group]
        for ci in range(columns):
            a=fig.add_subplot(grid[gi,ci*2]);b=fig.add_subplot(grid[gi,ci*2+1])
            if ci>=len(rr):
                a.axis('off');b.axis('off')
                if ci==0:a.text(0,.5,group+'\nNo eligible cached-layer case',fontsize=8)
                continue
            r=rr[ci]
            with Image.open(io.BytesIO(images[r['path']])) as im:a.imshow(im.convert('RGB'))
            a.axis('off');a.set_title(f"{group}\nLabel: {r['label']}\nTeacher: {r['teacher']}",fontsize=8)
            terms=np.array([r[k] for k in LAYERS]+[r['bias']])
            b.bar(range(13),terms,color=np.where(terms>=0,'#16836b','#c86a59'));b.axhline(0,color='black',linewidth=.6)
            b.set_xticks(range(13),[str(i) for i in range(1,13)]+['b'],fontsize=7)
            b.set_ylabel('Signed fixed-expert logit contribution',fontsize=7)
            b.set_title(f"Expert: {r['expert']}\ns={r['score']:.3f}; cut={r['threshold']:.3f}\nOutput: {r['final_output']}; error={r['reconstruction_error']:.1e}",fontsize=8)
    fig.suptitle(f'seed {seed} / {fold}; 50 epochs; weights 0.2/1.0\n{scope}; deterministic path-SHA cases; geology/permission review pending',fontsize=11)
    save(fig,folder/f'F4_cases_seed{seed}_{fold}')


def aggregate_figures(risks,curves,folder):
    import statistics as st
    ood=[r for r in risks if r['side']=='per_ood' and r['method']=='equal_complete_uni100']
    labels=sorted({r['label'] for r in ood})
    vals=[st.mean(float(r['far']) for r in ood if r['label']==n)*100 for n in labels]
    sd=[st.stdev(float(r['far']) for r in ood if r['label']==n)*100 for n in labels]
    fig,ax=plt.subplots(figsize=(10,4));ax.bar(labels,vals,yerr=sd,capsize=3,color='#16836b')
    ax.set(ylabel='OOD FAR (%)',title='Current candidate: two-Teacher mean / sample SD; each label held out in one fold')
    ax.tick_params(axis='x',rotation=30);save(fig,folder/'F3a_current_OOD_class_FAR')
    ids=[r for r in risks if r['side']=='per_id'];labels=sorted({r['label'] for r in ids})
    lookup={(r['teacher_seed'],r['fold'],r['method'],r['label']):r for r in ids}
    delta=[];groups=[]
    for n in labels:
        rr=[r for r in ids if r['method']=='equal_complete_uni100' and r['label']==n]
        delta.append(st.mean(float(r['correct_and_accepted'])-float(lookup[(r['teacher_seed'],r['fold'],'equal_sum',n)]['correct_and_accepted']) for r in rr)*100)
        groups.append(rr[0]['group'])
    colors={'tail':'#b06e35','middle':'#598bc0','head':'#788c84'}
    fig,ax=plt.subplots(figsize=(13,4));ax.bar(range(len(labels)),delta,color=[colors[g] for g in groups]);ax.axhline(0,color='black',linewidth=.6)
    ax.set_xticks(range(len(labels)),labels,rotation=65,ha='right',fontsize=8)
    ax.set(ylabel='Correct-and-accepted change (pp)',title='Current complete vs sum-only; descriptive mean over dependent seed-fold cells')
    save(fig,folder/'F3b_current_ID_class_cost')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,folds,title in zip(axes,[('fold1','fold2','fold3'),('fold4','fold5')],['Original three folds','Additional two folds']):
        for method,score,color in [('equal_complete_uni100','ovr','#16836b'),('equal_sum','ovr','#d19418'),
                                    ('last_complete_uni100','ovr','#7462b0'),('equal_oe_uni100','msp','#3576ad')]:
            rr=[r for r in curves if r['fold'] in folds and r['method']==method and r['score']==score]
            covers=sorted({float(r['target_calibration_coverage']) for r in rr})
            x=[st.mean(float(r['id_acceptance']) for r in rr if float(r['target_calibration_coverage'])==v)*100 for v in covers]
            y=[st.mean(float(r['macro_far']) for r in rr if float(r['target_calibration_coverage'])==v)*100 for v in covers]
            ax.plot(x,y,'o-',label=method,color=color)
            i=covers.index(.95);ax.scatter([x[i]],[y[i]],marker='*',s=100,color=color)
        ax.set(xlabel='Observed ID acceptance (%)',ylabel='Macro OOD FAR (%)',title=title);ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Fixed calibration targets 90/92.5/95/97.5%; star = locked ID95 target; descriptive means')
    fig.tight_layout();save(fig,folder/'F2_current_risk_coverage')
