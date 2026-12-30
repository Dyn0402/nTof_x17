"""leak.py -- what else can hide under the fitted capsule peak?  x crossing on the capsule plane, fit = capture template (free shift) + parabola as peak.py.  Test spectra: (a) crossing electrons in the data = events with a gated track in A and in C, early; (b) captures in the frames (sim/off_*); (c) template alone.  Number given: fitted peak / all tracks of the test spectrum. -> leak.csv"""
import os,sys,numpy as np,pandas as pd; os.chdir('../../holistic4/captrk'); sys.path.insert(0,'.'); sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); import height as HT; from simcap import load; from scipy.optimize import nnls
XB=np.arange(-150,151,10.); xc=(XB[1:]+XB[:-1])/2; ZM=239.6
def fit(h,v,cx,lo=-8,hi=8):
    best=None; w=1/np.sqrt(np.maximum(v,1))
    for s in np.arange(lo,hi+.1,1): t=np.histogram(cx+s,XB)[0]/len(cx); A=np.c_[t,np.ones(30),xc/100,(xc/100)**2]*w[:,None]; C=np.linalg.inv(A.T@A); p=C@A.T@(h*w); c=((h*w-A@p)**2).sum(); best=(c,s,p[0],C[0,0]**.5) if best is None or c<best[0] else best
    return best
d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','tanx','ms','trig_this_arm','point_like','q_total','intensity_e10']); d=d[(d.arm!='D')&~d.point_like&(d.intensity_e10>50)]; k=['tag','event_id']; two=d.groupby(k).arm.nunique(); two=two[two==2].index; O=[]
N,T,e=load('sim/off_*_arms.parquet'); r=np.random.default_rng(2)
for ia,a in enumerate('AC'):
    c,x0,_=HT.simh('simtrk.parquet',a,8); cx=(c.x-x0).to_numpy(); g=d[(d.arm==a)&d.trig_this_arm].sort_values('q_total',ascending=False).drop_duplicates(k); px=g.x_local-ZM*g.tanx; g=g.assign(px=px-np.median(px[g.ms.between(40,74)])); x=g[pd.MultiIndex.from_frame(g[k]).isin(two)]
    for nm,z in (('cross early 5-12',x[x.ms.between(5,12)]),('cross 12-25',x[x.ms.between(12,25)]),('cross late',x[x.ms>30])): h=np.histogram(z.px,XB)[0]; f=fit(h,h,cx); al=g[g.ms.between(*dict(zip(('cross early 5-12','cross 12-25','cross late'),((5,12),(12,25),(30,76))))[nm])]; O.append((nm,a,h.sum(),f[2],f[3],f[2]/h.sum(),f[0],h.sum()/np.histogram(al.px,XB)[0].sum()))
    q=e[e.arm==2+ia].sort_values('own_p',ascending=False).drop_duplicates(['job','seed','event']); s,_,_=HT.simh('simtrk.parquet',a,8); X=(q.um-ZM*q.tu*1.) if False else q.x0; xx=X-x0+r.normal(0,12,len(q)); h=np.histogram(xx,XB)[0]; f=fit(h,h,cx); O.append(('captures in the frames',a,h.sum(),f[2],f[3],f[2]/h.sum(),f[0],np.nan))
O=pd.DataFrame(O,columns='case arm n peak err frac chi2 share_of_all'.split()); O.to_csv('../../holistic6/earlytrk/leak.csv',index=False); print(O.round(3).to_string())
