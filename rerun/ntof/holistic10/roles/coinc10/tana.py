"""tana.py -- partner share of tracks from tpairs.parquet -> tdata.csv"""
import numpy as np,pandas as pd; from coin import EB,WB,OPP
R=pd.read_parquet('tpairs.parquet'); n=pd.read_csv('tn.csv').set_index(['arm','win','off']).n; R=R[R.arm!=R.a2]; I='ABCD'.index; R['rel']=[int(OPP[I(a)]==I(b)) for a,b in zip(R.arm,R.a2)]
c={}
for k,g in R.groupby(['arm','kind','a2','ch']):        # offset per pair of counters from all tracks
    d=g.dt[g.dt.abs()<80]; h,e=np.histogram(d,np.arange(-80,81,2)); s=np.convolve(h,np.ones(4),'same'); x=e[s.argmax()]; m=(d-x).abs()<10; c[k]=d[m].median()
R['d']=R.dt-[c[k] for k in zip(R.arm,R.kind,R.a2,R.ch)]; print({k:round(v,1) for k,v in c.items()}); O=[]
on=R.d.abs()<9; of=(R.d.abs()>100)&(R.d.abs()<900); f=18/1600
for (a,w,o),N in n.items():
    q=(R.arm==a)&(R.win==w)&(R.off==o)
    for kd,ths in((0,(.5,.8)),(1,(.3,.5))):
        for th in ths:
            for r in(0,1): m=q&(R.kind==kd)&(R.E>th)&(R.rel==r); x,y=(m&on).sum(),(m&of).sum()*f; O.append(dict(arm=a,win=w,off=o,kind='PW'[kd],th=th,rel=r,n=N,on=x,acc=y,share=100*(x-y)/N,err=100*(x+y*f)**.5/N))
O=pd.DataFrame(O); O.to_csv('tdata.csv',index=False); g=O.groupby(['win','off','kind','th','rel'])[['n','on','acc']].sum(); g['share']=100*(g.on-g.acc)/g.n; g['err']=100*(g.on+g.acc*f)**.5/g.n; print(g.round(3).to_string())
h=np.histogram(R.d[(R.win==0)],np.arange(-60,61,4))[0]; print(h.tolist())
