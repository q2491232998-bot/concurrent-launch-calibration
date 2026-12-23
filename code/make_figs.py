"""Figures 'frontier' and 'weeks' for the revised paper, drawn from experiment/round2/results."""
import matplotlib as mpl, matplotlib.pyplot as plt, pandas as pd
import os; os.makedirs('figs',exist_ok=True)
F='figs/'; INK,INK2,GRID='#191919','#666666','#e4e4e4'; BL,OR='#257de0','#f47230'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7.5,'axes.edgecolor':'#b5b5b5','axes.labelcolor':INK,'text.color':INK,'xtick.color':INK2,'ytick.color':INK2,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42})
R=pd.read_csv('../results/independent_test/all_variants.csv'); a=R[(R['scope']=='ALL')&(R['phase']=='all')].set_index('method')
fig,axs=plt.subplots(1,2,figsize=(6.9,2.8)); path=['Concurrent map','eta=0.02','eta=0.05','Proposed','eta=0.2','eta=0.4']; et=['0','','','0.1','','0.4']
OFF={'avg':{'Pooled-CP':(6,2,'left'),'Aligned map':(6,-2,'left'),'TQA-E':(6,-3,'left'),'CPTD-R':(-2,6,'right'),'PID (fast)':(-6,2,'right'),'TQA-E + concurrent':(-3,7,'right'),'CPTD-R + concurrent':(5,-9,'left'),'Mature pool + tracker':(5,5,'left')},
     'dPL':{'Pooled-CP':(6,-3,'left'),'Aligned map':(6,-2,'left'),'TQA-E':(-6,-2,'right'),'CPTD-R':(-4,6,'right'),'PID (fast)':(6,0,'left'),'TQA-E + concurrent':(-6,-7,'right'),'CPTD-R + concurrent':(4,5,'left'),'Mature pool + tracker':(-6,-4,'right')}}
NM={'Pooled-CP':'Mature pool','Aligned map':'Aligned pool','TQA-E + concurrent':'TQA-E*','CPTD-R + concurrent':'CPTD-R*'}
for ax,(k,t) in zip(axs,(('avg','Average coverage error (pp)'),('dPL','Decile loss vs. raw (%)'))):
    ax.grid(color=GRID,lw=.6); ax.set_axisbelow(True); ax.tick_params(length=2,width=.5); q=a.loc[path]; ax.plot(q['ser'],q[k],color=BL,lw=1.7,marker='o',ms=4.2,mec='white',mew=.6,zorder=4)
    for e,x,y in zip(et,q['ser'],q[k]):
        if e: ax.annotate(('CLC, $\\eta=$' if e=='0.1' else '$\\eta=$')+e,(x,y),xytext=(0,-11) if k=='avg' or e=='0' else ((20,17) if e=='0.1' else (3,7)),textcoords='offset points',ha='center',fontsize=6.8,fontweight='bold' if e=='0.1' else 'normal')
    for m,(dx,dy,ha) in OFF[k].items():
        con='conc' in m; ax.plot(a.loc[m,'ser'],a.loc[m,k],'o' if con else ('D' if 'ature' in m or m=='Pooled-CP' else 's'),color='white' if con else (INK if 'ature' in m or m=='Pooled-CP' else '#8a8a8a'),mec=BL if con else 'white',ms=5.2,zorder=5); ax.annotate(NM.get(m,m),(a.loc[m,'ser'],a.loc[m,k]),xytext=(dx,dy),textcoords='offset points',ha=ha,fontsize=6.8,color=INK2)
    ax.set_xlabel('Series deviation (pp)'); ax.set_ylabel(t); ax.set_xlim(1.2,2.75)
axs[0].set_ylim(0,1.6); axs[1].set_ylim(-.7,1.75); fig.tight_layout(w_pad=1.5); fig.savefig(F+'frontier.pdf'); fig.savefig(F+'frontier.png',dpi=130); plt.close(fig)
W={'Raw forecast':([3.17,3.68,3.39,2.91,3.46,3.27,3.72,2.88],'#8a8a8a',':','x'),'Aligned pool':([2.48,2.48,2.08,1.5,1.82,2.13,2.27,1.84],OR,'--','s'),'Mature pool':([1.63,1.86,1.68,1.53,1.53,1.39,1.7,1.64],INK,'-.','D'),'CLC':([2.69,1.78,1.38,1.45,1.18,1.52,1.67,1.5],BL,'-','o')}
fig,ax=plt.subplots(figsize=(5.2,2.35)); ax.grid(axis='y',color=GRID,lw=.6); ax.set_axisbelow(True); ax.tick_params(length=2,width=.5)
for l,(v,c,ls,m) in W.items(): ax.plot(range(1,9),v,color=c,ls=ls,marker=m,ms=4,lw=1.8 if l=='CLC' else 1.3,label=l)
ax.set_ylim(0,4); ax.set_xlabel('Week since launch'); ax.set_ylabel('Coverage error (pp)'); fig.legend(*ax.get_legend_handles_labels(),frameon=False,ncol=4,fontsize=7.2,loc='upper center',handlelength=3); fig.tight_layout(rect=(0,0,1,.93)); fig.savefig(F+'weeks.pdf'); fig.savefig(F+'weeks.png',dpi=130)
