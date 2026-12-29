"""early.py -- Geant4 of role room, no target: plastic pulses per 7e12 p from 20 us, by time, beam part (npn) and beam-edge part with / without lead in the lower pipe. -> early_mc.csv"""
import sys,os,glob,numpy as np,pandas as pd; H='/media/ucla/work/ntof_pass2/holistic3/room/'; sys.path.insert(0,H); os.chdir(H); import ana
S={'beam':('eos/nplate','condor/nplate.sub','npn_'),'edge lead':('eos/mains2','condor/mains2.sub','rn_no_ins'),'edge nolead':('eos/mains2','condor/mains2.sub','rn_no_nopb'),'photons of the edge':('eos/mains2','condor/mains2.sub','rg_no_ins'),'photons of the beam':('eos/mains2','condor/mains2.sub','bg_no_ins')}
TB=np.array([20,30,50,80,120,200,300,500,800,1300,2000,4000,8000,20000])*1e3; R=[]
for s,(d,sub,pre) in S.items():
    J={t:j for t,j in ana.jobs([sub]).items() if t.startswith(pre) and os.path.exists(f'{d}/{t}_clu.root')}; n={}
    for j in J.values(): n[(j['lo'],j['hi'])]=n.get((j['lo'],j['hi']),0)+j['n']
    print(s,len(J),'windows',sorted(n),flush=True); X=[]
    for t,j in J.items():
        a=ana.uproot.open(f'{d}/{t}_clu.root')['clu'].arrays(['p','g','arm','t','kind','Z','E0','y'],library='np'); w=(ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else ana.npulse(j['lo'],j['hi']))/n[(j['lo'],j['hi'])]
        for i in(0,1): X.append(np.c_[a['t'],a['p'][:,i],a['kind'],a['Z'],a['E0'],a['arm'],np.full(len(a['t']),w)])
    X=np.concatenate(X); X=X[X[:,1]>.3]
    for q,(lo,hi) in {'.3-1':(.3,1),'soft 1-1.75':(1,1.75),'1.75-3':(1.75,3),'hard 3-7':(3,7)}.items():
        m=(X[:,1]>=lo)&(X[:,1]<hi); h,_=np.histogram(X[m,0],TB,weights=X[m,6]); v,_=np.histogram(X[m,0],TB,weights=X[m,6]**2)
        for i in range(len(h)): R.append(dict(src=s,cls=q,t0=TB[i]/1e3,t1=TB[i+1]/1e3,n=h[i],e=v[i]**.5))
R=pd.DataFrame(R); R.to_csv('/media/ucla/work/ntof_pass2/holistic5/lead/early_mc.csv',index=False); pd.set_option('display.width',250)
for q,g in R.groupby('cls'): print(q); print(g.assign(x=[f'{a:.2f}+-{b:.2f}' for a,b in zip(g.n,g.e)]).pivot(index='t0',columns='src',values='x').to_string())
