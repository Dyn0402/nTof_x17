"""t1c.py -- time of each wall end relative to the plastic pulse (+-400 ns) for late plastic pulses 3-9 MeV, and for lone ends (other end of the group absent within +-15 ns): where is the other end? Also raw context: does the missing end have an earlier pulse shortly before (dead time / pile-up of the pulse finder)?"""
import glob,numpy as np,pandas as pd,scint_cal as SC
H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; fs=sorted(f for f in glob.glob(H+'run_*.parquet') if 'bunches' not in f)[::4]; HT={}; LO=[]
E=np.r_[-2000:2001:5]
for f in fs:
    b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=pd.read_parquet(f); d=d[d.bunch.isin(b.bunch)&(d.t_ns>4.4e7)]; d['k']=(d.bunch-d.bunch.min()).astype('f8')*1e8+d.t_ns
    for a in range(4):
        A='ABCD'[a]; p=d[d.det==a+4].copy(); p['E']=np.where(p.detn==1,SC.plastic_MeV(p.mV,A+'1')[0],SC.plastic_MeV(p.mV,A+'2')[0]); p=p[(p.E>=3)&(p.E<9)]; t=p.k.to_numpy(); w=d[d.det==a]; X={}
        for e in range(1,9): u=w[w.detn==e].sort_values('k'); X[e]=(u.k.to_numpy(),u.mV.to_numpy())
        def nr(e,t,W): ks,mv=X[e]; j=np.clip(np.searchsorted(ks,t),1,len(ks)-1); j=np.where(np.abs(ks[j]-t)<np.abs(ks[j-1]-t),j,j-1); return ks[j]-t,mv[j]
        for g in range(4):
            q={}
            for i in(1,2): q[i]=nr(2*g+i,t,0)
            for i in(1,2):
                dt,mv=q[i]; s=np.abs(dt)<30; o=np.abs(q[3-i][0])<30; k=s&~o&(mv>15); LO.append(pd.DataFrame(dict(arm=A,g=g+1,present=i,t0=dt[k],mv=mv[k],dto=q[3-i][0][k],mo=q[3-i][1][k],E=p.E.to_numpy()[k])))
                h=np.histogram(dt,E)[0]; HT[A,g,i]=HT.get((A,g,i),0)+h
                LO.append(pd.DataFrame(dict(arm=A,g=g+1,present=0,t0=dt[s&o],mv=mv[s&o],dto=q[3-i][0][s&o],mo=q[3-i][1][s&o],E=0.)))
L=pd.concat(LO); L.to_parquet('t1c.parquet'); 
for k,h in HT.items(): c=(E[:-1]+E[1:])/2; print(k,'peak',c[h.argmax()],'in +-30',h[np.abs(c)<30].sum(),'30-60',h[(np.abs(c)>=30)&(np.abs(c)<60)].sum(),'60-200',h[(np.abs(c)>=60)&(np.abs(c)<200)].sum(),'200-2000',h[(np.abs(c)>=200)].sum())
l=L[L.present>0]; print(len(l),(L.present==0).sum()/2); x=l.dto; print('missing end: nearest pulse of it at',np.histogram(x,[-1e12,-1e5,-1e4,-2000,-1000,-500,-200,-100,-60,-30,30,60,100,200,500,1000,2000,1e4,1e5,1e12])); print(l.groupby(['arm','g','present']).size().unstack())
