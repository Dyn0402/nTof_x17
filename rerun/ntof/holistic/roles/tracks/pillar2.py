"""pillar2.py -- (1) triangular lattice test at 4.49 mm: rate and charge amplitude at reciprocal vectors every 10 degrees, halves of the runs; strip harmonics avoided off 0/90 deg. (2) long periods in x and y (20-60 mm), beam halves, cosmics."""
import numpy as np,pandas as pd
rng=np.random.default_rng(1)
for a in 'ACD':
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['run','cosmic','ms','x_local','y_local','q_total'],filters=[('gated','==',True)]); d=d[(d.x_local.abs()<130)&(d.y_local.abs()<110)&(d.cosmic|(d.ms>=26))]
    S={'even':d[~d.cosmic&((d.run//2)%2==0)],'odd':d[~d.cosmic&((d.run//2)%2==1)],'off':d[d.cosmic]}
    for n,q in S.items():
        if len(q)>300000: q=q.sample(300000,random_state=1)
        S[n]=q; 
    def amp(q,k,th,ch=True):
        x,y=q.x_local.to_numpy(float),q.y_local.to_numpy(float); w=np.cos(np.pi*x/260)**2*np.cos(np.pi*y/220)**2; ph=np.exp(2j*np.pi*k*(np.cos(th)*x+np.sin(th)*y)); l=np.log(q.q_total.to_numpy(float).clip(100,1e5)); l=np.clip(l-np.median(l),-1.2,1.2); l-=np.average(l,weights=w)
        return 200*abs((w*ph).sum())/w.sum(),200*abs((w*l*ph).sum())/w.sum(),200*np.sqrt((w**2).sum())/w.sum()*.886
    for n in ('even','odd'):
        q=S[n]; out=[]
        for t in range(0,180,10):
            r=max((amp(q,k,np.radians(t+dt)) for k in (1/3.93,1/3.89,1/3.85) for dt in (-.6,0,.6)),key=lambda z:z[0]+z[1]); out.append(f'{t}:{r[0]:.2f}/{r[1]:.2f}')
        print(a,n,'rate/charge amp [%] by angle',' '.join(out),'noise',round(r[2],2))
    P=np.arange(18,66,1.3)
    for ax,th in (('x',0),('y',90)):
        for n in S: print(a,ax,n,len(S[n]),' '.join(f'{p:.0f}:{amp(S[n],1/p,np.radians(th))[0]:.1f}' for p in P))
