
import pandas as pd,numpy as np,os,json,sys
import matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
W='/content/work'; O=f'{W}/out'; os.makedirs(f'{O}/figs',exist_ok=True)
R=pd.read_csv(f'{W}/res3/boot3.csv'); Q=pd.read_csv(f'{W}/res_real/boot3.csv') if os.path.exists(f'{W}/res_real/boot3.csv') else None
LAB={'Raw':'Raw forecast','Pooled-CP':'Mature pool (Pooled-CP)','Aligned map':'Aligned pool','Concurrent map':'Concurrent pool','TQA-B':'TQA-B','TQA-E':'TQA-E','CPTD-M':'CPTD-M','CPTD-R':'CPTD-R','LPCI':'LPCI','Proposed':'CLC (proposed)'}
GR=[('No donors',['Raw','Local-CP','ACI','PID (slow)','PID (fast)']),('Donor pool only',['Pooled-CP','Aligned map','Concurrent map']),('Published methods, aligned pool',['TQA-B','TQA-E','CPTD-M','CPTD-R','LPCI']),('Same adaptation, concurrent pool',['TQA-B + concurrent','TQA-E + concurrent','CPTD-M + concurrent','CPTD-R + concurrent']),('Concurrent pool with tracker',['Proposed']),('Exploratory, added after the protocol run',['Mature pool + tracker','Aligned pool + tracker'])]
lab=lambda m:LAB.get(m,m.replace(' + concurrent',''))
f=lambda x,d:(f'{x:.{d}f}' if round(x,d)!=0 else f'{0:.{d}f}').replace('-','$-$')
def rows(D,scope,phase): return D[(D['scope']==scope)&(D['phase']==phase)].set_index('method')
def main(D,scope,fn,groups):
    a,w=rows(D,scope,'all'),rows(D,scope,'d1-7'); L=[]
    for g,ms in groups:
        ms=[m for m in ms if m in a.index]
        if not ms: continue
        L.append(f'\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{g}}}}}\\\\')
        for m in ms:
            r,v=a.loc[m],w.loc[m]; c=lambda k,d:f'{f(r[k],d)} & [{f(r[k+"_lo"],d)}, {f(r[k+"_hi"],d)}]'
            L.append(f'\\quad {lab(m)} & {c("avg",2)} & {c("ser",2)} & {f(r["dTL"],1)} & {f(r["dPL"],1)} & {f(v["avg"],2)} \\\\')
        L.append('\\addlinespace[2pt]')
    open(f'{O}/{fn}','w').write('\n'.join(L[:-1])+'\n')
main(R,'ALL','tab_main_rows.tex',GR)
# differences CLC minus other, with intervals
a=rows(R,'ALL','all'); L=[]
for m in ['Raw','PID (fast)','Pooled-CP','Aligned map','TQA-B','TQA-E','CPTD-M','CPTD-R','LPCI','Concurrent map','TQA-E + concurrent','CPTD-R + concurrent','Mature pool + tracker']:
    if m not in a.index: continue
    r=a.loc[m]; c=lambda k,d:f'{f(r["d_"+k],d)} & [{f(r["d_"+k+"_lo"],d)}, {f(r["d_"+k+"_hi"],d)}]'; n=lab(m)+(', concurrent pool' if '+ conc' in m else ''); L.append(f'{n} & {c("avg",2)} & {c("ser",2)} & {c("dTL",1)} & {c("dPL",1)} \\\\')
open(f'{O}/tab_diff_rows.tex','w').write('\n'.join(L)+'\n')
P=[('divvy','Bike-CH'),('cabi','Bike-DC'),('auwind','Wind-AU'),('npm','npm')]; L=[]
for m in ['Raw','PID (fast)','Pooled-CP','Aligned map','TQA-E','CPTD-R','LPCI','Concurrent map','TQA-E + concurrent','Proposed','Mature pool + tracker']:
    q=[rows(R,p,'all') for p,_ in P]
    if m in q[0].index: L.append(lab(m)+(', concurrent' if '+ conc' in m else '')+' & '+' & '.join(f'{f(x.loc[m,"avg"],2)} & {f(x.loc[m,"ser"],2)} & {f(x.loc[m,"dTL"],1)}' for x in q)+' \\\\')
open(f'{O}/tab_panel_rows.tex','w').write('\n'.join(L)+'\n')
if Q is not None:
    L=[]
    for m in ['Raw','Local-CP','ACI','PID (fast)','Pooled-CP','Aligned map','TQA-E','CPTD-R','Concurrent map','TQA-E + concurrent','Proposed','Mature pool + tracker']:
        q=[(rows(Q,p,'d1-7'),rows(Q,p,'all')) for p in ('newstations','newwind')]; L.append(lab(m)+(', concurrent' if '+ conc' in m else '')+' & '+' & '.join(f'{f(x[0].loc[m,"avg"],2)} & {f(x[1].loc[m,"avg"],2)} & {f(x[1].loc[m,"ser"],2)} & {f(x[1].loc[m,"dTL"],1)}' for x in q)+' \\\\')
    open(f'{O}/tab_real_rows.tex','w').write('\n'.join(L)+'\n')
if os.path.exists(f'{W}/res_dev/boot3.csv'):
    V=pd.read_csv(f'{W}/res_dev/boot3.csv'); L=[]
    for t,ms in (('No adaptation',[('Mature pool','Mature','Pooled-CP'),('Aligned pool','Aligned','Aligned map'),('Concurrent pool','Concurrent','Concurrent map')]),('With tracker',[('Mature pool','Mature + tracker','Mature pool + tracker'),('Aligned pool','Aligned + tracker','Aligned pool + tracker'),('Concurrent pool (CLC)','Concurrent + tracker','Proposed')])):
        L.append(f'\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{t}}}}}\\\\')
        for n,a_,b_ in ms:
            c=[]
            for D,m in ((V,a_),(R,b_)): x,y=rows(D,'ALL','all').loc[m],rows(D,'ALL','d1-7').loc[m]; c+=[f(y['avg'],2),f(x['avg'],2),f(x['ser'],2),f(x['dTL'],1)]
            L.append(f'\\quad {n} & '+' & '.join(c)+' \\\\')
        L.append('\\addlinespace[2pt]')
    open(f'{O}/tab_pools_rows.tex','w').write('\n'.join(L[:-1])+'\n')
# figures
INK,INK2,GRID='#191919','#666666','#e4e4e4'; BL,OR,AQ='#257de0','#f47230','#00b894'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','DejaVu Sans'],'font.size':7.5,'axes.edgecolor':'#b5b5b5','axes.labelcolor':INK,'text.color':INK,'xtick.color':INK2,'ytick.color':INK2,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42,'axes.titlesize':8,'axes.titleweight':'bold'})
def base(ax,g='both'): ax.grid(axis=g,color=GRID,lw=.6); ax.set_axisbelow(True); ax.tick_params(length=2,width=.5)
AD=[('No adaptation','Aligned map','Concurrent map'),('Tracker','Aligned pool + tracker','Proposed'),('TQA-B','TQA-B','TQA-B + concurrent'),('TQA-E','TQA-E','TQA-E + concurrent'),('CPTD-M','CPTD-M','CPTD-M + concurrent'),('CPTD-R','CPTD-R','CPTD-R + concurrent')]
fig,axs=plt.subplots(1,3,figsize=(6.9,2.75),sharey=True)
for ax,(k,t) in zip(axs,(('avg','Average coverage error (pp)'),('ser','Series deviation (pp)'),('dTL','Tail loss vs. raw (%)'))):
    base(ax,'x')
    for i,(n,x,z) in enumerate(AD):
        for m,c,dy,mk,l in ((x,OR,-.14,'s','Aligned pool'),(z,BL,.14,'o','Concurrent pool')):
            r=a.loc[m]; ax.plot([r[k+'_lo'],r[k+'_hi']],[i+dy]*2,color=c,lw=1.3,zorder=3); ax.plot(r[k],i+dy,mk,color=c,ms=5,mec='white',mew=.7,zorder=4,label=l if i==0 else None)
    for i,m in ((0,'Pooled-CP'),(1,'Mature pool + tracker')): r=a.loc[m]; ax.plot([r[k+'_lo'],r[k+'_hi']],[i+.36]*2,color='#191919',lw=1.1,zorder=3); ax.plot(r[k],i+.36,'D',color='#191919',ms=4,mec='white',mew=.6,zorder=4,label='Mature pool' if i==0 else None)
    ax.set_xlabel(t); ax.set_yticks(range(len(AD))); ax.set_yticklabels([q[0] for q in AD]); ax.tick_params(axis='y',labelcolor=INK)
    if k!='dTL': ax.set_xlim(0)
    else: ax.axvline(0,color='#b5b5b5',lw=.7)
axs[0].invert_yaxis(); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=3,frameon=False); fig.tight_layout(rect=(0,0,1,.92),w_pad=1); fig.savefig(f'{O}/figs/pools.pdf'); fig.savefig(f'{O}/figs/pools.png',dpi=130); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(6.9,2.6)); path=['Concurrent map','eta=0.02','eta=0.05','Proposed','eta=0.2','eta=0.4']; et=['0','0.02','0.05','0.1','0.2','0.4']
for ax,(k,t) in zip(axs,(('avg','Average coverage error (pp)'),('dPL','Decile loss vs. raw (%)'))):
    base(ax); q=a.loc[path]; ax.plot(q['ser'],q[k],color=BL,lw=1.6,marker='o',ms=4,mec='white',mew=.6,zorder=4)
    for e,(x,y) in zip(et,zip(q['ser'],q[k])): ax.annotate(('$\\eta$='+e) if e in('0','0.4') else e,(x,y),xytext=(0,6),textcoords='offset points',ha='center',fontsize=6.5,fontweight='bold' if e=='0.1' else 'normal')
    for m in ['Pooled-CP','Aligned map','TQA-E','CPTD-R','LPCI','TQA-E + concurrent','CPTD-R + concurrent','PID (fast)']:
        if m in a.index: con='conc' in m; ax.plot(a.loc[m,'ser'],a.loc[m,k],'o' if con else 's',color='white' if con else '#8a8a8a',mec=BL if con else 'white',ms=5.5,zorder=3); ax.annotate(lab(m).replace(' (Pooled-CP)','')+('*' if con else ''),(a.loc[m,'ser'],a.loc[m,k]),xytext=(5,-8 if con else 3),textcoords='offset points',fontsize=6.5,color=INK2)
    ax.set_xlabel('Series deviation (pp)'); ax.set_ylabel(t); ax.margins(x=.12,y=.16)
axs[0].set_ylim(0); fig.tight_layout(w_pad=1.5); fig.savefig(f'{O}/figs/frontier.pdf'); fig.savefig(f'{O}/figs/frontier.png',dpi=130); plt.close(fig)

import glob,warnings; warnings.simplefilter('ignore')
if os.path.exists(f'{W}/res_stag/boot3.csv'):
    G=pd.read_csv(f'{W}/res_stag/boot3.csv'); u,v=rows(G,'ALL','all'),rows(G,'ALL','d1-7'); L=[]
    for t,ms in (('No adaptation',['Mature','Aligned','Staggered','Concurrent']),('Tracker',['Mature + tracker','Aligned + tracker','Staggered + tracker','Concurrent + tracker']),('TQA-E',['Mature + TQA-E','Aligned + TQA-E','Staggered + TQA-E','Concurrent + TQA-E']),('CPTD-R',['Aligned + CPTD-R','Staggered + CPTD-R'])):
        L.append(f'\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{t}}}}}\\\\')
        for m in ms: r=u.loc[m]; nm={'Mature':'Mature pool','Aligned':'Aligned pool, one launch date','Staggered':'Aligned pool, four launch dates','Concurrent':'Concurrent pool'}[m.split(' + ')[0]]; L.append(f'\\quad {nm} & {f(r["avg"],2)} & {f(r["ser"],2)} & {f(r["dTL"],1)} & {f(r["dPL"],1)} & {f(v.loc[m,"avg"],2)} \\\\')
        L.append('\\addlinespace[2pt]')
    open(f'{O}/tab_stag_rows.tex','w').write('\n'.join(L[:-1])+'\n')
K=[('Raw','Raw forecast','#8a8a8a',':','x'),('Aligned map','Aligned pool',OR,'--','s'),('Pooled-CP','Mature pool',INK,'-.','D'),('Proposed','CLC (proposed)',BL,'-','o')]; acc={k[0]:[] for k in K}
for fn in glob.glob(f'{W}/res3/*_main.npz'):
    z=np.load(fn)
    for k in acc: h=z[f'{k}|I'].astype('float32'); wv=h.reshape(h.shape[0],h.shape[1],8,7,2); acc[k].append(np.nanmean(100*np.abs(np.nanmean(wv,axis=(1,3))-np.array([.8,.95])),axis=(0,2)))
fig,ax=plt.subplots(figsize=(4.6,2.3)); base(ax,'y')
for k,l,c,ls,mk in K: ax.plot(range(1,9),np.mean(acc[k],0),color=c,ls=ls,marker=mk,ms=4,lw=1.8 if k=='Proposed' else 1.3,label=l)
ax.set_ylim(0); ax.set_xlabel('Week since launch'); ax.set_ylabel('Coverage error (pp)'); ax.legend(frameon=False,ncol=2,fontsize=7,loc='upper right',bbox_to_anchor=(1,1.18)); fig.tight_layout(); fig.savefig(f'{O}/figs/weeks.pdf'); fig.savefig(f'{O}/figs/weeks.png',dpi=130); print({k:np.mean(v,0).round(2).tolist() for k,v in acc.items()})
print('tables and figures written',os.listdir(O))
