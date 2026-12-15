"""Generate native statistical charts from aggregate data and development diagnostics."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
base=Path(__file__).resolve().parents[1]
out=base/'outputs/plots'
out.mkdir(parents=True, exist_ok=True)
diag=base/'results/diagnostics'
def read(f):
    with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def save(name):
    for ext in ['png','pdf']:
        plt.savefig(out/(name+'.'+ext),dpi=600,facecolor='white')
    plt.close()
mpl.rcParams.update({'font.family':['DejaVu Sans','WenQuanYi Zen Hei'],'font.size':8.5,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,
    'axes.spines.left':False,'xtick.major.size':2,'ytick.major.size':0})
blue='#21699a'
grey='#506474'
lt=read(diag/'train_counts.csv')
n=np.array([int(r['Train-ID']) for r in lt])
assert len(n)==36 and n.sum()==90770 and np.all(np.diff(n)<=0)
f,ax=plt.subplots(figsize=(6.45,2.63))
f.subplots_adjust(left=.098,right=.99,bottom=.272,top=.83)
for i,(c,name) in enumerate(zip([blue,'#6696b1','#c0d4df'],['头部','中部','尾部'])):
    j=np.arange(i*12,i*12+12)
    ax.bar(j,n[j],width=.74,color=c,edgecolor=grey,linewidth=.42)
    ax.text((i+.5)/3,1.075,f'{name}（{n[j].sum():,} 张）',ha='center',transform=ax.transAxes)
    if i:ax.axvline(12*i-.5,color='#738698',ls=':',lw=.7)
ax.set_yscale('log')
ax.set_ylim(180,44000)
ax.set_xlim(-.65,35.7)
ticks=[200,500,1000,2000,5000,10000,20000]
ax.set_yticks(ticks,[f'{v:,}' for v in ticks],fontsize=7.8)
ax.tick_params(axis='y',which='minor',left=False)
ax.set_xticks(range(36),['\n'.join(a['中文标签']) for a in lt],fontsize=7.7)
ax.text(.01,25600,'21,892',fontsize=7.5)
ax.text(35.52,308,'262',ha='right',fontsize=7.5)
ax.set_axisbelow(True)
ax.grid(axis='y',color='#e2e8ec',lw=.55)
ax.set_ylabel('训练照片数（对数刻度）')
save('图3_训练集类别分布')
print('组内样本数',n.reshape(3,12).sum(1))
curves=read(diag/'开发集诊断_分位数.csv')
summ=read(diag/'开发集诊断_汇总.csv')
fig,axs=plt.subplots(1,3,figsize=(6.45,2.25))
fig.subplots_adjust(left=.124,right=.986,top=.815,bottom=.27,wspace=.22)
for i,ax in enumerate(axs):
    ax.set_title(['(a)  通道均值','(b)  峰值与均值之差','(c)  最大支持分数'][i],fontsize=9,pad=9)
    for j in range(4):
        for k in (['level'],['peak'],['maximum','id_support'])[i]:
            c=blue if k=='id_support' else '#93451f'
            sub=[r for r in curves if int(r['arm'])==j]
            q=np.array([float(r[k]) for r in sub]).reshape(20,99).mean(0)
            lo,med,hi=q[[9,49,89]]
            y=3-j+((.122 if k=='id_support' else -.122) if i==2 else 0)
            ax.plot([lo,hi],[y,y],color=c,linewidth=1.2)
            ax.plot(med,y,'s' if k=='id_support' else 'o',color=c,ms=4)
    ax.set_yticks([3,2,1,0],['仅已知','仅均匀项','仅绝对项','联合约束'] if not i else [])
    ax.set_ylim(-.49,3.49)
    ax.grid(axis='x',color='#dce4e8',lw=.5)
    ax.set_axisbelow(True)
    if i==2:ax.set_xticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
fig.legend(handles=[mpl.lines.Line2D([],[],color=c,marker=m,lw=1,label=t,ms=4) for c,m,t in
    [('#93451f','o','留出未知类'),(blue,'s','开发已知样本（仅图 c）')]],
    loc='lower center',ncol=2,frameon=False,borderaxespad=.1)
save('图5_辅助监督响应')
tables=base/'results/tables'
byclass=read(tables/'per_class.csv')
core=[r for r in byclass if r['method']=='equal_complete_uni100' and r['role']=='test_id' and r['scenario']=='original']
assert len(core)==72
assert {r['label']:int(r['train_n']) for r in core}=={r['label']:int(r['Train-ID']) for r in lt}
fig=plt.figure(figsize=(6.5,3.72))
gs=fig.add_gridspec(2,2,left=.195,right=.94,bottom=.124,top=.86,hspace=.96,wspace=.38,height_ratios=[1,1.48])
a=fig.add_subplot(gs[0,:])
a.invert_yaxis()
a.set_xlim(0,100)
a.set_yticks(range(3),['头部','中部','尾部'])
for j,g in enumerate(['head','middle','tail']):
    col=lambda k:np.mean([float(r[k]) for r in core if r['group']==g])*100
    t,u=col('correct_and_accepted'),col('acceptance')
    a.barh(j,t,color=blue,height=.71,label='正确且接受' if j==0 else '')
    a.barh(j,u-t,left=t,color='#8db0c6',height=.71,label='接受但错名' if j==0 else '')
    a.barh(j,100-u,left=u,color='#d8e3e9',height=.71,label='拒绝' if j==0 else '')
    for x,n,c in [(t/2,t,'white'),((t+u)/2,u-t,'black'),(105,100-u,'black')]:
        a.text(x,j,f'{n:.2f}',ha='center',va='center',color=c,fontsize=8)
    a.plot([100.4,101.6],[j,j],color=grey,lw=.6,clip_on=False)
a.legend(ncol=3,frameon=False,loc='lower right',bbox_to_anchor=(1.07,1.01),borderaxespad=0)
fig.text(.008,.914,'(a)  各频数组的决策构成（%）',fontsize=9.2)
fig.text(.008,.491,'(b)  未知误接受率与尾类正确保留率（%）',fontsize=9.2)
raw=read(tables/'per_seed_original.csv')
m=['equal_complete_uni100','strong_bindisc_bce','strong_bindisc_mlp36','strong_energy_gap2_l010','strong_imood_logit_adjust_l050']
for i,key in enumerate(['macro_far','tail_correct_accepted']):
    ax=fig.add_subplot(gs[1,i])
    ax.set_yticks(range(5),['Sum-OvR','BinDisc','MLP-BinDisc','Energy-bounded','ImOOD 适配'] if i==0 else [])
    ax.set_ylim(4.5,-.5)
    ax.set_xlim(*[(17,28.5),(70.8,75.8)][i])
    ax.grid(axis='x',lw=.55,color='#dce4e8')
    ax.set_axisbelow(True)
    for j,mm in enumerate(m):
        v=[float(r[key])*100 for r in raw if r['method']==mm and r['scenario']=='original']
        assert len(v)==2
        ax.errorbar(np.mean(v),j,xerr=np.ptp(v)/2,fmt='o' if not j else 's',ms=4.6,capsize=2.8,lw=1,color=blue if not j else grey)
    ax.set_xlabel(['未知宏 FAR（越低越好）','Tail C&A（越高越好）'][i])
save('图6_长尾已知类别表现')


