"""Publication-export figures from fixed records; all labels are English."""
from pathlib import Path
import io
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from PIL import Image

from analysis import GROUPS,LAYERS

COLORS=dict(equal_uniform='#16836b',last_uniform='#7462b0',equal_sum='#d19418',equal_oe050_msp='#3576ad')


def save(fig,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','svg','png'):
        fig.savefig(path.with_suffix('.'+ext),dpi=150,bbox_inches='tight',
                    metadata={'Creator':'P3 fixed development evidence'})
    plt.close(fig)


def pipeline(out):
    fig,ax=plt.subplots(figsize=(11,5))
    ax.set(xlim=(0,11),ylim=(0,5));ax.axis('off')
    def box(x,y,w,h,text,color='#eef3f8'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06',facecolor=color,edgecolor='#345'))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,color='#345'))
    box(.1,2.1,1.3,.8,'Mineral\nimage')
    box(1.9,1.9,2.3,1.2,'DINOv2-B/14 + ID LoRA\nFrozen for head fitting\n12 normalized CLS layers')
    arrow((1.4,2.5),(1.9,2.5))
    box(4.7,3.1,2.5,.9,'Last-layer Teacher\n36-class argmax')
    box(4.7,1.1,2.5,1.3,'Equal 12-layer average\nscaled by last CLS norm\n36 independent OvR logits')
    arrow((4.2,2.8),(4.7,3.55));arrow((4.2,2.2),(4.7,1.8))
    box(7.7,1.2,2.9,1.1,'max sigmoid >= ID95 cut?\nYes: Teacher class\nNo: unknown','#e6f4ee')
    arrow((7.2,1.8),(7.7,1.8));arrow((7.2,3.55),(9.1,2.3))
    box(7.7,3.5,2.9,.85,'Calibration uses ID only\nThreshold stays fixed','#fff4d9')
    arrow((9.1,3.5),(9.1,2.3))
    ax.text(.2,.25,'Head training: weighted OvR ID objective + 0.2 all-class negative sum + 0.5 uniform relative loss\nLayer contributions explain a fixed expert logit; they are not mineral-property or image-region causal evidence.',fontsize=9)
    save(fig,out/'F1_pipeline')


def operating_curves(rows,out,cells):
    fig,axes=plt.subplots(len(cells),1,figsize=(7,3.5*len(cells)),squeeze=False)
    for ax,(seed,fold) in zip(axes[:,0],cells):
        subset=[r for r in rows if r['teacher_seed']==seed and r['fold']==fold]
        for method in COLORS:
            rr=[r for r in subset if r['method']==method]
            ax.plot([r['evaluation_ID_acceptance'] for r in rr],[r['macro_FAR'] for r in rr],
                    'o-',label=method,color=COLORS[method])
            point=[r for r in rr if r['target_ID_coverage']==.95][0]
            ax.scatter(point['evaluation_ID_acceptance'],point['macro_FAR'],marker='*',s=110,color=COLORS[method],zorder=5)
        ax.set(xlabel='Observed development ID acceptance',ylabel='Macro OOD FAR',title=f'seed {seed} / {fold}; star = ID95 calibration target',ylim=(0,1))
        ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
    fig.tight_layout();save(fig,out/'F2_operating_curves')


def class_risk(ood,id_delta,out):
    labels=list(dict.fromkeys(r['label'] for r in ood))
    fig,ax=plt.subplots(figsize=(9,4))
    vals=[np.mean([r['far'] for r in ood if r['label']==label]) for label in labels]
    sd=[np.std([r['far'] for r in ood if r['label']==label],ddof=1) if len([r for r in ood if r['label']==label])==2 else 0. for label in labels]
    ax.bar(labels,vals,yerr=sd,color=COLORS['equal_uniform'],capsize=3)
    ax.set(ylabel='OOD false acceptance rate',ylim=(0,1),title='Fixed candidate; two-seed mean and sample SD when available')
    ax.tick_params(axis='x',rotation=25);save(fig,out/'F3a_OOD_class_FAR')
    labels=list(dict.fromkeys(r['label'] for r in id_delta))
    colors={'tail':'#b06e35','middle':'#598bc0','head':'#788c84'}
    fig,ax=plt.subplots(figsize=(13,4))
    vals=[100*np.mean([r['correct_accepted_delta'] for r in id_delta if r['label']==label]) for label in labels]
    groups=[next(r['group'] for r in id_delta if r['label']==label) for label in labels]
    ax.bar(np.arange(len(labels)),vals,color=[colors[g] for g in groups])
    ax.axhline(0,color='black',linewidth=.6)
    ax.set_xticks(np.arange(len(labels)),labels,rotation=65,ha='right',fontsize=8)
    ax.set(ylabel='Correct-and-accepted change (pp)',title='Equal vs last: descriptive mean across seeds/folds; shared ID images')
    ax.legend(handles=[Patch(color=c,label=g) for g,c in colors.items()],fontsize=8)
    save(fig,out/'F3b_ID_class_cost')


def case_panel(cases,images,out,seed,fold):
    columns=max([sum(r['outcome_group']==g for r in cases) for g in GROUPS]+[1])
    fig=plt.figure(figsize=(5.5*columns,3*len(GROUPS)))
    grid=fig.add_gridspec(len(GROUPS),columns*2,width_ratios=[1,1.4]*columns,wspace=.35,hspace=.8)
    for gi,group in enumerate(GROUPS):
        rr=[r for r in cases if r['outcome_group']==group]
        for ci in range(columns):
            a=fig.add_subplot(grid[gi,ci*2]);b=fig.add_subplot(grid[gi,ci*2+1])
            if ci>=len(rr):
                a.axis('off');b.axis('off')
                if ci==0:a.text(0,.5,group+'\nNo available evidence case',fontsize=9)
                continue
            r=rr[ci]
            with Image.open(io.BytesIO(images[r['path']])) as im:
                a.imshow(im.convert('RGB'))
            a.axis('off')
            a.set_title('\n'.join(textwrap.wrap(group,30))+f"\nTrue: {r['label']}\nTeacher: {r['teacher']}",fontsize=8)
            values=np.array([r[k] for k in LAYERS]+[r['bias']])
            b.bar(np.arange(13),values,color=np.where(values>=0,'#16836b','#cc6a5d'))
            b.axhline(0,color='black',linewidth=.6)
            b.set_xticks(np.arange(13),[str(i) for i in range(1,13)]+['b'],fontsize=7)
            b.set_title(f"Expert: {r['expert']}\ns={r['score']:.3f}, cut={r['threshold']:.3f}, margin={r['score_margin']:+.3f}\noutput: {r['final_output']}",fontsize=8)
            b.set_ylabel('Signed expert-logit contribution',fontsize=8)
    fig.suptitle(f'Development cases: seed {seed}, {fold}; sparse evidence pool; path-SHA selection',fontsize=12,y=.995)
    save(fig,out/f'F4_cases_seed{seed}_{fold}')


def loss_curves(histories,out,cells):
    fig,axes=plt.subplots(len(cells),1,figsize=(8,3.4*len(cells)),squeeze=False)
    for ax,(seed,fold) in zip(axes[:,0],cells):
        for (s,f,name),h in histories.items():
            if (s,f)!=(seed,fold):continue
            ax.plot([r['epoch'] for r in h],[r['id_loss'] for r in h],label=name)
        ax.set(xlabel='Epoch',ylabel='Own ID-objective loss',title=f'{seed}/{fold}: objectives differ, vertical levels are not performance rankings')
        ax.legend(fontsize=7,ncol=3);ax.grid(alpha=.2)
    fig.tight_layout();save(fig,out/'F5_ID_loss_history')


def margin_distributions(population,out,cells):
    fig,axes=plt.subplots(len(cells),1,figsize=(8,3.1*len(cells)),squeeze=False)
    for ax,(seed,fold) in zip(axes[:,0],cells):
        rows=[r for r in population if r['teacher_seed']==seed and r['fold']==fold]
        for name,color in [('ID correct','#16836b'),('ID wrong','#cc6a5d'),('OOD','#3576ad')]:
            rr=[r for r in rows if (r['role']=='dev_ood' if name=='OOD' else r['role']=='dev_id' and r['teacher_correct']==(name=='ID correct'))]
            if rr:ax.hist([r['score_margin'] for r in rr],bins=np.linspace(-1,1,61),density=True,histtype='step',label=name,color=color)
        ax.axvline(0,color='black',linestyle='--',linewidth=.8)
        ax.set(xlabel='Max-sigmoid score minus fixed threshold',ylabel='Within-group density',title=f'{seed}/{fold}: fixed candidate')
        ax.legend(fontsize=8)
    fig.tight_layout();save(fig,out/'F6_score_margin_distribution')
