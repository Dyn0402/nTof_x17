"""fluct_sim.py -- relative variance of the charge of one chamber from pulse to pulse, if every phase-space particle is independent: sum(w q^2) / sum(w q)^2, w = expected particles per pulse of 8.5e12 p."""
import uproot,glob,os,numpy as np
W='/media/ucla/work/ntof_pass2/holistic9/flashbeam/out/'; IX=[2,1,3,0]
def part(f,early):
    r=uproot.open(f); run=r['FlashRun'].arrays(library='np'); a,b,n=int(run['ps_first'][0]),int(run['ps_last'][0]),int(run['nEvents'][0]); e=r['FlashEvt'].arrays(['drift','driftT','ps_w'],library='np')
    w=e['ps_w']*(b-a)/n*.5*.86; q=e['drift'][:,IX]/26.; return (w[:,None]*q).sum(0),(w[:,None]*q*q).sum(0),(w[:,None]*q**3).sum(0),q,w
for t in('none','he'):
    S=np.zeros(4);S2=np.zeros(4);S3=np.zeros(4)
    for k in('B1','N','G','F'):
        fs=[f for f in glob.glob(f'{W}{t}_new_{k}*_t0.root')]; o=[]
        for f in fs:
            try:o.append(part(f,0))
            except Exception as x: print(f,x)
        s,s2,s3=[np.mean([x[i] for x in o],0) for i in range(3)]; S+=s;S2+=s2;S3+=s3; q=np.concatenate([x[3] for x in o]); w=np.concatenate([x[4] for x in o])/len(o)
        print(t,k,len(fs),'charge e6',(s/1e6).round(2),'effective deposit e3',(s2/s/1e3).round(0),'particles per pulse with a deposit (A)',round(w[q[:,0]>0].sum()))
    print(t,'ALL charge',(S/1e6).round(2),'rms per pulse %',(100*np.sqrt(S2)/S).round(1),'effective deposit e3',(S2/S/1e3).round(0),'N_eff',(S**2/S2).round(0),'cubic size e3',(S3/S2/1e3).round(0))
