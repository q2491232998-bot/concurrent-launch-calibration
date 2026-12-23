
import pandas as pd,numpy as np,os
W='/content/work'; O=f'{W}/out3'; os.makedirs(O,exist_ok=True); H=pd.read_csv(f'{W}/res_r3/hypotheses.csv'); R=pd.read_csv(f'{W}/res_r3/boot3.csv')
f=lambda x,d:(f'{x:.{d}f}' if round(x,d)!=0 else f'{0:.{d}f}').replace('-','$-$')
T={'H1':'H1: aligned pool, four vs.\\ one launch date','H2a':'H2a: mature pool + tracker vs.\\ TQA-E, usual setting','H2b':'H2b: mature pool + tracker vs.\\ CLC','H3':'H3: mature pool with vs.\\ without tracker'}; M={'avg':'Average cov.\\ error','ser':'Series deviation'}
L=[]
for _,r in H[H['scope']=='ALL'].iterrows(): L.append(f"{T[r.hypothesis]} & {M[r.measure]} & {f(r['diff'],2)} & [{f(r.lo,2)}, {f(r.hi,2)}] & $<{r.limit:g}$ & {'yes' if r.confirmed in (True,'True') else 'no'} \\\\")
open(f'{O}/tab_hyp_rows.tex','w').write('\n'.join(L)+'\n')
P=[('subway','Subway'),('pedestrian','Pedestrian'),('road','Road'),('temp','Temperature'),('cran','CRAN')]; L=[]
for h in ('H1','H2a','H2b','H3'): L.append(h+' & '+' & '.join(f"{f(x['diff'],2)} & [{f(x.lo,2)}, {f(x.hi,2)}]" for p,_ in P for x in [H[(H['scope']==p)&(H.hypothesis==h)].iloc[0]])+' \\\\')
open(f'{O}/tab_hyp_panel_rows.tex','w').write('\n'.join(L)+'\n')
a=R[(R['scope']=='ALL')&(R['phase']=='all')].set_index('method'); w=R[(R['scope']=='ALL')&(R['phase']=='d1-7')].set_index('method'); L=[]
for t,ms in (('No donors',[('Raw','Raw forecast'),('Local-CP','Local-CP'),('PID (fast)','PID (fast)')]),('Donor pool only',[('Mature','Mature pool'),('Aligned','Aligned pool, one launch date'),('Staggered','Aligned pool, four launch dates'),('Concurrent','Concurrent pool')]),
             ('With tracker',[('Mature + tracker','Mature pool'),('Aligned + tracker','Aligned pool, one launch date'),('Staggered + tracker','Aligned pool, four launch dates'),('Concurrent + tracker','Concurrent pool (CLC)')]),
             ('With TQA-E',[('Mature + TQA-E','Mature pool'),('Aligned + TQA-E','Aligned pool, one launch date'),('Staggered + TQA-E','Aligned pool, four launch dates'),('Concurrent + TQA-E','Concurrent pool')])):
    L.append(f'\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{t}}}}}\\\\')
    for m,n in ms: r=a.loc[m]; L.append(f"\\quad {n} & {f(r['avg'],2)} & [{f(r.avg_lo,2)}, {f(r.avg_hi,2)}] & {f(r.ser,2)} & [{f(r.ser_lo,2)}, {f(r.ser_hi,2)}] & {f(r.dTL,1)} & {f(r.dPL,1)} & {f(w.loc[m,'avg'],2)} \\\\")
    L.append('\\addlinespace[2pt]')
open(f'{O}/tab_conf_rows.tex','w').write('\n'.join(L[:-1])+'\n')
for q in sorted(os.listdir(O)): print('==',q); print(open(f'{O}/{q}').read())
q=R[(R['phase']=='all')&(R['scope']!='ALL')].pivot_table(index='method',columns='scope',values=['avg','ser','dTL'],sort=False).round(2); q.to_csv(f'{O}/by_panel.csv'); print(q.to_string())
