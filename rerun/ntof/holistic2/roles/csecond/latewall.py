"""latewall.py -- C has a one-sided tail of second tracks that arrive 200-480 ns late.  Is the late track a prompt electron with a wrong time?  Then its own wall group fires WITH the trigger (|dt|<40 ns). A random track's group does not (4 %). Input cache_wall2.parquet (wall2.py) -> latewall.csv"""
from simsplit import *
W=pd.read_parquet(O+'cache_wall2.parquet'); B0=pd.read_parquet(H+'close/pairb_beam.parquet'); k=['arm','tag','event_id']; W=W[W.kind=='pair'].drop_duplicates(k); b=B0[B0.fm<.85].drop_duplicates(k)[k+['tb1','tb2','f1','f2','x_n_strips1','x_n_strips2']]; b['tag']=b.tag.astype(str); b['arm']=b.arm.astype(str); W['arm']=W.arm.astype(str); W=W.merge(b,on=k); l2=W.tb2>W.tb1; W['al']=np.where(l2,W.a2,W.a1); W['ae']=np.where(l2,W.a1,W.a2); W['tl']=np.where(l2,W.tb2,W.tb1); W['te']=np.where(l2,W.tb1,W.tb2); W['lateweak']=l2; q=W[(W.g1!=W.g2)&(W.e1>10)&(W.e2>10)&(abs(W.te)<150)]; out=[]
for a in 'AC':
    for lo,hi in ((-150,100),(100,200),(200,300),(300,480),(480,700)):
        g=q[(q.arm==a)&q.tl.between(lo,hi)]; p=(g.al>8).mean(); pe=(g.ae>8).mean(); s=lambda p:np.sqrt(max(p*(1-p),.01)/len(g)); out.append(dict(arm=a,lo=lo,hi=hi,n=len(g),late_leg_wall=p,e1=s(p),early_leg_wall=pe,e2=s(pe),late_is_weaker=g.lateweak.mean()))
X=pd.DataFrame(out); print(X.round(3).to_string()); X.to_csv(O+'latewall.csv',index=False)
# single tracks of own triggers: the same tail?
for a in 'AC':
    e=pd.read_parquet(O+f'ev_{a}.parquet'); print(a,[c for c in e.columns][:40]) if a=='A' else None
    if 'tb' in e: 
        t=e[e.n==1].tb; print(a,'single tracks, share of arrival > 200 ns: %.4f, 200-480: %.4f, < -200: %.4f'%((t>200).mean(),t.between(200,480).mean(),(t<-200).mean()),np.percentile(t,[16,50,84]).round())
