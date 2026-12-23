
import subprocess,time
W='/content/work'
while 'ALL DONE' not in open(f'{W}/logs/r3_run.log').read(): time.sleep(2)
for t,a in (('r3_test',[f'{W}/r3_test.py','res_r3']),('maketab3',[f'{W}/maketab3.py'])): print(t,subprocess.run(['python','-u',*a],stdout=open(f'{W}/logs/{t}.log','w'),stderr=subprocess.STDOUT).returncode,time.strftime('%T'),flush=True)
print('ALL DONE',flush=True)
