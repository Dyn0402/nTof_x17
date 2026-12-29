"""height4b.py -- claim 3, own estimator without templates: mean height where the track crosses the capsule plane (|h - centre| < 45 mm), signal |px|<20 minus side bands 45-90 mm; capture = window minus late sample. The same estimator on Geant4 captures and 12B (reconstruction errors added). gap = (data cap - data 12B) - (sim cap - sim 12B). -> height4b.csv"""
import caps as K,numpy as np,pandas as pd,sys; sys.argv=['x']; sys.path.insert(0,'../captrk'); import height as HT
B=np.arange(-120,61,3.); hc=(B[1:]+B[:-1])/2; d=pd.read_parquet(K.C+'trk.parquet',columns=['tag','event_id','arm','x_local','y_local','tanx','tany','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total']); d=d[(d.arm!='D')&~d.point_like&d.trig_this_arm&(d.intensity_e10>50)&(d.ms>=4)&(d.ms<74)]; O=[]; rng=np.random.default_rng(1)
import os; os.chdir('../captrk')
SI={a:(HT.simh('simtrk.parquet',a,3)[0],HT.simh('simb12.parquet',a,2)[0]) for a in 'AC'}; os.chdir('../ref4b')
for a in 'AC':
    g=d[d.arm==a].sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id']); px=g.x_local-K.ZM*g.tanx; g=g.assign(m=(px-np.median(px[g.ms>40])).abs(),y=g.y_local-K.ZM*g.tany,v=g.y_local); c0=np.median(g.y[(g.ms>40)&(g.m<20)])
    # rows of the chamber: equalise acceptance by weighting nothing; use the same rows for data and simulation
    V=np.arange(-200,201,25.)
    def H(m,v,y,w=None): return np.histogram2d(v[m],y[m],(V,B),weights=None if w is None else w[m])[0]
    SG=lambda q:H((q.m<20).to_numpy(),q.v.to_numpy(),q.y.to_numpy())-20/45*H(q.m.between(45,90).to_numpy(),q.v.to_numpy(),q.y.to_numpy())
    sc,sb=[(lambda s:H((s.m<20).to_numpy(),s.v.to_numpy(),s.h.to_numpy()))(z) for z in SI[a]]
    lm=(g.ms>40); 
    def mean(h,c): k=abs(hc-c)<45; r=h[:,k]; n=r.sum(1); mu=(r*hc[k]).sum(1); return n,mu
    def shift(D,S):  # shift that brings the simulated mean, row by row, to the data
        dd=np.arange(-14,14.1,.5); out=[]
        for s in dd:
            Ss=np.array([np.interp(hc-s,hc,r) for r in S]); n1,m1=mean(D,c0); n2,m2=mean(Ss,c0); ok=(n2>.02*n2.max())&(n1>0); out.append(((m1-n1*m2/np.maximum(n2,1e-9))[ok]).sum()/n1[ok].sum())
        return np.interp(0,-np.array(out),dd) if out[0]>out[-1] else np.interp(0,np.array(out),dd)
    for h in('all','even','odd'):
        q=g if h=='all' else g[(g.nrun%2)==(h=='odd')]; L=SG(q[q.ms>40]); nL=((q.ms>40)&(q.m<20)).sum()
        for lo,hi in((4,12),(8,25)):
            w=q[q.ms.between(lo,hi)]; D=SG(w); PK=pd.read_csv('caps.csv').query("`var`=='chance off' and cls=='ded+par'"); PK=PK[(PK.lo>=lo)&(PK.hi<=hi)]; fL=(PK.late.sum()/(PK.late+PK.caps).sum()); r=[]
            # late part: its share of capsule tracks, from recorded counts bin by bin
            cap=np.zeros_like(D); 
            for z in PK.itertuples(): x=w[w.ms.between(z.lo,z.hi)]; Dx=SG(x); cap+=Dx-L/L.sum()*Dx.sum()*z.late/(z.late+z.caps)
            s0=shift(L,sb); s1=shift(cap,sc)
            for _ in range(25):
                Dn=D+rng.normal(size=D.shape)*np.sqrt(np.abs(H((w.m<90).to_numpy(),w.v.to_numpy(),w.y.to_numpy()))*.6+1); r.append(shift(cap+Dn-D,rng.poisson(np.maximum(sc,0)/12)*1.))
            O.append(dict(arm=a,half=h,lo=lo,hi=hi,b12=-35+s0,cap=-35+s1,gap=s1-s0,err=np.std(r))); print(O[-1],flush=True)
O=pd.DataFrame(O); O.to_csv('height4b.csv',index=False)
for lo in(4,8): z=O[(O.half=='all')&(O.lo==lo)]; w=1/z.err**2; print(lo,'A+C gap %.2f +- %.2f'%((z.gap*w).sum()/w.sum(),w.sum()**-.5))
