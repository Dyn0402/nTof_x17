"""lx_wall.py OUT RUN... (on lxplus) pulses per bunch of the four walls and the plastics, from the BunchNumber branch only, with the proton list"""
import sys,os,time,numpy as np,uproot
out=sys.argv[1]; D='root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run%s.root'
for r in sys.argv[2:]:
    o=f'{out}/w_{r}.npz'
    if os.path.exists(o): continue
    t0=time.time()
    try:
        f=uproot.open(D%r); K={k.split(';')[0] for k in f.keys()}
        P=f['PKUP'].arrays(['BunchNumber','PulseIntensity','psTime'],library='np') if 'PKUP' in K else {}
        n=int(P['BunchNumber'].max())+2 if len(P.get('BunchNumber',[])) else 1; C={}
        for d in ('WALA','WALB','WALC','WALD','PSSA'):
            if d not in K: continue
            c=np.zeros(1,int)
            N=f[d].num_entries
            for i in range(0,N,10000000):
                h=np.bincount(f[d]['BunchNumber'].array(entry_start=i,entry_stop=min(i+10000000,N),library='np')); m=max(len(c),len(h)); c=np.pad(c,(0,m-len(c)))+np.pad(h,(0,m-len(h)))
            C[d]=c
        np.savez_compressed(o,**C,**{'P_'+k:v for k,v in P.items()}); print(r,n,{k:int(v.sum()) for k,v in C.items()},round(time.time()-t0,1),flush=True)
    except Exception as e: print(r,'ERR',repr(e)[:150],flush=True)
