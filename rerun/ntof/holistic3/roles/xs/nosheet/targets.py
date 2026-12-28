"""targets.py -- outside share from the runs without target, again: gain of every single bar from ref3 (gains_c.csv) instead of one gain per arm, cosmics subtracted, 12B of production taken from its own 40-79 ms rate. Data only, no Geant4. ratio(t): y_none = R x captures_prod + x x 12B_prod, 4-20 ms. -> targets.csv"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/yields'); from lib import *; import pandas as pd
G=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/ref3/room2/gains_c.csv').set_index(['per','bar']).H; TAU=29.14; W=np.array([4,8,12,16,20.]); NO=[224345,224347,224349,224353]; REF=[224540,224548,224570]; C=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic2/escale/red/cosm.parquet'); T_=C.ms_total.iloc[0]/1e3
def col(rs,tmax):
    o=[];Q=0;nb=0
    for r in rs:
        P,dt,bl,q=prep(r); Q+=q.sum(); nb+=len(q)
        for s,sg in((0,1),(150,-1)): x=P[(np.abs(P['dt']-np.array(dt)[P['arm']]-s)<40)&(P['t_us']<tmax*1e3)]; o.append(np.stack([x['arm'],x['bar'],x['t_us']/1e3,x['w'],x['p'],np.full(len(x),sg),x['bunch']+1e6*(r%1000)],1))
    d=pd.DataFrame(np.concatenate(o),columns=['a','bar','t','w','p','s','b']); d=d.sort_values('p',ascending=False); return d,Q,nb
N,QN,nN=col(NO,20); R,QR,nR=col(REF,79.5); print('pulses',QN,nN,QR,nR,'cosmic seconds',T_)
def one(d): d=d.copy(); d['k']=np.round(d.t*2e3); return d.drop_duplicates(['b','a','bar','k','s'])      # one candidate per bar within 0.5 us
N,R=one(N),one(R); out=[]
for f in (1.,1.25,1.5,2.):
    for a in range(4):
        for b in(1,2):
            k=f'{ARM[a]}{b}'; g=G['none',k]/G['prod',k]; cut=f*PT[a]
            if cut*g<50: continue
            n=N[(N.a==a)&(N.bar==b)&(N.w>=WT[a])&(N.p>=cut*g)]; r=R[(R.a==a)&(R.bar==b)&(R.w>=WT[a])&(R.p>=cut)]; c=C[(C.arm==a)&(C[f'p{b}']>=cut)&(C[['s0','s1','s2','s3']].max(axis=1)>=WT[a])]; cz=len(c)/T_
            h=lambda d,Q,nb,e:(np.histogram(d.t,e,weights=d.s)[0]-cz*np.diff(e)*1e-3*nb,np.histogram(d.t,e)[0]+1.)
            y,v=h(n,QN,nN,W); p,vp=h(r,QR,nR,W); y,v,p,vp=y/QN,v/QN**2,p/QR,vp/QR**2; L,vL=h(r,QR,nR,np.array([40.,79.])); L=L[0]/QR; fl=np.exp(-40/TAU)-np.exp(-79/TAU); z=L/fl*(np.exp(-W[:-1]/TAU)-np.exp(-W[1:]/TAU)); cp=p-z
            X=np.stack([cp,z],1); q=np.array([.15,.15])
            for _ in range(3): e2=v+q[0]**2*vp; Ci=np.linalg.inv((X/e2[:,None]).T@X); q=Ci@(X/e2[:,None]).T@y
            out.append(dict(f=f,bar=k,gain=g,cut_mV=cut*g,R=q[0],x=q[1],ex=np.hypot(Ci[1,1]**.5,q[1]*vL[0]**.5/QR/L),chi2=((y-X@q)**2/e2).sum(),b12_prod=L/fl,late_only=(y[-1]-q[0]*cp[-1])/z[-1]))
T=pd.DataFrame(out); T.to_csv('targets.csv',index=False); print(T.round(3).to_string())
for f,t in T.groupby('f'): w=1/t.ex**2; m=(t.x*w).sum()/w.sum(); print(f'cut {f} x edge: x = {m:.3f} +- {w.sum()**-.5:.3f}, chi2 {(w*(t.x-m)**2).sum():.1f} / {len(t)-1}; arms',{a:round((q.x/q.ex**2).sum()/(1/q.ex**2).sum(),3) for a,q in t.groupby(t.bar.str[0])})
