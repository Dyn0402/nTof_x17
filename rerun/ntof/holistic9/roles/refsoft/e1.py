import numpy as np
from ntof_calorimetry import scint_cal as sc
TB=np.array([1.008,1.6,2.5,4,7,11,20.]); O={}
for p,r in(('none',224345),('B4C',224450),('3He',224457)):
    z=np.load(f'../../holistic4/hard/p_{r}.npz'); P=z['P']; b=z['bunches']; P=P[P['liq']==0]; d0=P['det'].min(); arm,det=P['arm'].astype(int),P['det'].astype(int)-d0; t=(P['tof']-P['tf'])/1e6
    e=np.zeros(len(P))
    for i in range(8):
        k=(arm==i//2)&(det==i%2); e[k]=sc.plastic_MeV(P['mV'][k].astype(float),'ABCD'[i//2]+str(i%2+1),run=r)[0]
    q=np.zeros(int(max(b[:,0].max(),P['bunch'].max()))+1); q[b[:,0].astype(int)]=b[:,1]/7e12; qq=q[P['bunch']]; ded=qq>.8; Q=np.array([q[q<=.8].sum(),q[q>.8].sum()]); nb=np.array([((q>0)&(q<=.8)).sum(),(q>.8).sum()]); ok_=qq>0; P,arm,det,t,e,ded,qq=[x[ok_] for x in(P,arm,det,t,e,ded,qq)]
    print('==',p,r,'Q par/ded',Q.round(1),'n',nb,'flash-less',(P['tf']<=0).mean())
    for nm,lo,hi in(('soft 1-2.5',1,2.5),('2.5-3',2.5,3),('hard 3-7',3,7),('3-5',3,5),('5-7',5,7),('7-10',7,10)):
        N=np.array([[((e>=lo)&(e<hi)&(ded==c)&(t>=a)&(t<b_)).sum() for a,b_ in zip(TB[:-1],TB[1:])] for c in(0,1)]); T=N.sum(1)/Q; R=(N[1]/Q[1])/(N[0]/Q[0]); dR=R*np.sqrt(1/N[0]+1/N[1]); tot=T[1]/T[0]; 
        print(f'{nm:10s} per 7e12: {N.sum()/Q.sum():.0f}  ded/par {tot:.3f}+-{tot*np.sqrt(1/N[0].sum()+1/N[1].sum()):.3f}  by time '+' '.join(f'{x:.3f}+-{y:.3f}' for x,y in zip(R,dR)))
    # gap analysis: previous pulse (any >.3 MeV?) in same bar
    S=np.zeros((3,12)); GE=np.r_[0,50,100,200,500,1000,2000,5000,1e4,2e4,5e4,1e5,1e6]; EX=S.copy(); C=np.zeros((3,2)); 
    for i in range(8):
        k=np.flatnonzero((arm==i//2)&(det==i%2)); ky=P['bunch'][k]*1e9+P['tof'][k]; o=np.argsort(ky); k=k[o]; ky=ky[o]; g=np.diff(ky,prepend=-1e9); ok=(t[k]>1.008)&(t[k]<20)
        # local rate: from bunches-averaged rate in time bins per class
        ed=np.geomspace(1.,20.3,60)
        for c in(0,1):
            kc=ok&(ded[k]==c); h=np.histogram(t[k][ded[k]==c],ed)[0]/nb[c]/np.diff(ed)/1e6  # per ns
            rate=h[np.clip(np.digitize(t[k],ed)-1,0,58)]
            for j,(lo,hi) in enumerate(((1,2.5),(3,7),(.0,99))):
                x=kc&(e[k]>=lo)&(e[k]<hi); S[j]+=np.histogram(g[x],GE)[0]; 
                rr=rate[x]; EX[j]+=[(np.exp(-rr*a)-np.exp(-rr*b_)).sum() for a,b_ in zip(GE[:-1],GE[1:])]; C[j]+=[ (rr*100).sum(), x.sum()]
    print(' gap to previous pulse in the same bar, measured/expected for a random (Poisson) stream; bins ns',GE.astype(int)); 
    for j,n in enumerate(('soft','hard','all')): print('  ',n,(S[j]/EX[j]).round(2),'excess share %',((S[j]-EX[j])/C[j,1]*100).round(2),' chance of a pulse in the 100 ns before: %.4f'%(C[j,0]/C[j,1]))
    np.savez(f'e1_{p}.npz',S=S,EX=EX)
