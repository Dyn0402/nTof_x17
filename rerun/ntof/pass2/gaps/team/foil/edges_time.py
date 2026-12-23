"""edges_time.py -- (1) are the long columns near the frame also there on the bench? (2) is D's (and C's, A's) map static in time? per epoch: T map / epoch median velocity, compared cell by cell with the map of the other epochs; amplitude of the pattern"""
from fl import *; import bmap,map2,pandas as pd
rng=np.random.default_rng(6); E=np.arange(12.5,101,12.5)
Bf={'A':['long_run_resist_490V_drift_1000V/mx17_3'],'C':['long_run/mx17_6','resist_det6_435V_det7_435V_drift_700V/mx17_6','resist_det6_445V_det7_445V_drift_700V/mx17_6'],'D':['long_run/mx17_7','resist_det6_435V_det7_435V_drift_700V/mx17_7','resist_det6_445V_det7_445V_drift_700V/mx17_7']}
print('bench edge profiles (T, all runs scaled to the first run\'s median)')
for arm in 'ACD':
    Q=[];s0=None
    for f in Bf[arm]:
        d,_=bmap.ev(bmap.B/f/'col.npz'); Q.append(d)
    G=fitter(arm,Q[0]['X'].shape[1]); Ts=[np.mean([G.fit(np.median(d[p],0))[1] for p in 'XY']) for d in Q]
    for lab,u0,u1 in (('x 50..125',50,125),('x -75..0',-75,0)):
        for sg in (-1,1):
            r=[]
            for i in range(7):
                num=den=n=0
                for d,t0 in zip(Q,Ts):
                    t=200-sg*d['v']; k=(d['u']>u0)&(d['u']<u1)&(t>=E[i])&(t<E[i+1])
                    if k.sum()<20: continue
                    num+=k.sum()*np.mean([G.fit(np.median(d[p][k],0))[1] for p in 'XY'])/t0; den+=k.sum()
                r.append('  .  ' if den==0 else '%.3f(%d)'%(num/den,den))
            print(arm,lab,'top' if sg>0 else 'bottom',' '.join(r))
print('time: epochs by run'); EP=[(80,90),(91,120),(121,146),(149,149),(150,162)]; F=np.arange(-200,201,50.)
for arm in 'ACD':
    d=map2.ev(arm); G=fitter(arm); i,j=np.digitize(d['v'],F)-1,np.digitize(d['u'],F)-1; M=[]
    for a,b in EP:
        s=(d['run']>=a)&(d['run']<=b); m=np.full((8,8),np.nan); e=m.copy()
        for y in range(8):
            for x in range(8):
                k=np.flatnonzero(s&(i==y)&(j==x))
                if len(k)<40: continue
                k=k if len(k)<800 else rng.choice(k,800,False)
                f=lambda q:np.mean([G.fit(np.median(d[p][q],0))[1] for p in 'XY']); m[y,x]=f(k); e[y,x]=np.std([f(rng.choice(k,len(k))) for _ in range(8)])
        m[(m<450)|(m>1450)|(e>80)]=np.nan; M.append((m,e))
    for n,((m,e),ep) in enumerate(zip(M,EP)):
        o=np.nanmean([q[0]/np.nanmedian(q[0]) for l,q in enumerate(M) if l!=n],0); k=np.isfinite(m)&np.isfinite(o)&(e>0)
        x,y,w=np.log(o[k]),np.log(m[k]),m[k]/np.hypot(e[k],.01*m[k]); s,c=np.polyfit(x,y,1,w=w,cov='unscaled'); r=(y-np.polyval(s,x))*w
        print(arm,ep,'cells',k.sum(),'level %.0f ns'%np.exp(s[1]),'pattern amplitude %.2f +- %.2f'%(s[0],c[0,0]**.5),'corr %.3f'%np.corrcoef(x,y)[0,1],'chi2/n %.1f/%d'%((r**2).sum(),k.sum()-2),'rms resid %.1f %%'%(100*np.std(y-np.polyval(s,x))))
