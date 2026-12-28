"""run_s2.py -- queue of hall_s2 jobs, 2 at a time (resumable). Slices the S1 files; every slice holds all classes in proportion. Output /tmp/beamsim_g4/runs/<part>_<first>.rec/json/log"""
import subprocess,os,sys,time
S='/media/ucla/work/ntof_pass2/holistic3/beamsim/source/'; O='/tmp/beamsim_g4/runs/'; os.makedirs(O,exist_ok=True)
Q=[]; NA,NF=int(sys.argv[1]),int(sys.argv[2]); C=20000
for i in range(max(NA,NF)):
    if i<NA: Q.append(('ap',i*C))
    if i<NF: Q.append(('face',i*C))
run=[]
while Q or run:
    run=[p for p in run if p.poll() is None]
    while Q and len(run)<2:
        k,f=Q.pop(0); o=f'{O}{k}_{f:07d}'
        if os.path.exists(o+'.log'): continue
        run.append(subprocess.Popen(['nice','-n','5','/tmp/beamsim_g4/build/hall_s2','--source',f'{S}S1_{k}.npy','--first',str(f),'--n',str(C),'--out',o,'--config','ours','--physics','Shielding','--seed',str(7000+f//C+(5000 if k=='face' else 0))],stdout=open(o+'.log','w'),stderr=subprocess.STDOUT)); print(time.strftime('%H:%M:%S'),k,f,flush=True)
    time.sleep(3)
print('done',flush=True)
