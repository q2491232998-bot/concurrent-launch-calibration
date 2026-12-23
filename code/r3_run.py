
import subprocess,time,os
W='/content/work'; MD=('chronos2','tirex','timesfm25'); PN=('road','pedestrian','cran','subway','temp'); t0=time.time()
def drive(m): return [subprocess.Popen(['python','-u',f'{W}/r3_fc.py',m,p],stdout=open(f'{W}/logs/r3fc_{m}_{p}.log','w'),stderr=subprocess.STDOUT) for p in ()]
Q={m:list(PN) for m in MD}; run={}; ev=[]; evr=[]
ready=lambda p:os.path.exists(f'{W}/data/r3_{p}.parquet') and time.time()-os.path.getmtime(f'{W}/data/r3_{p}.parquet')>3
while any(Q.values()) or run or ev or evr:
    for m in MD:
        if m in run and run[m][1].poll() is not None: print('forecast',m,run[m][0],run[m][1].returncode,round(time.time()-t0),'s',flush=True); (ev.append((m,run[m][0])) if run[m][1].returncode==0 else None); del run[m]
        if m not in run:
            r=[p for p in Q[m] if ready(p)]
            if r: Q[m].remove(r[0]); run[m]=(r[0],subprocess.Popen(['python','-u',f'{W}/r3_fc.py',m,r[0]],stdout=open(f'{W}/logs/r3fc_{m}_{r[0]}.log','w'),stderr=subprocess.STDOUT))
    evr=[(j,q) for j,q in evr if q.poll() is None or print('eval',*j,q.returncode,round(time.time()-t0),'s',flush=True)]
    if ev and len(evr)<2 and not any(Q.values()) and len(run)<2: j=ev.pop(0); evr.append((j,subprocess.Popen(['python','-u',f'{W}/r3_eval.py',*j],stdout=open(f'{W}/logs/r3ev_'+'_'.join(j)+'.log','w'),stderr=subprocess.STDOUT)))
    time.sleep(1)
print('ALL DONE',flush=True)
