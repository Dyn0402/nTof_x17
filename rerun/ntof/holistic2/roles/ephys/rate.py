"""rate.py -- item 1: tracks per 1e12 protons and ms, corrected for DREAM live fraction and working channels, dedicated against parasitic; second way per own-arm trigger. -> rate.csv"""
from lib import *
c=['run','arm','cls','ms','point_like','corner_fake','trig_this_arm','dca_source_mm','event_id','subrun','tag']
d=tracks(c); d=d[~d.point_like&~d.corner_fake&d.arm.isin(['A','C'])]; D=den(); E=np.r_[1.05,1.5,np.arange(2,30,1.),30,35,40,50,60,74]
d['w']=1/live(d.ms,d.cls); d['i']=np.digitize(d.ms,E)-1; d['own']=b(d.trig_this_arm); R=[]
for (a,cl),g in d.groupby(['arm','cls']):
    q=D[(D.arm==a)&(D.cls==cl)]; prot=q.drop_duplicates('key').protons.sum(); n0=q.drop_duplicates('key').pulses.sum(); ow=q.groupby('lo').own.sum()
    for i in range(len(E)-1):
        z=g[g.i==i]; lo,hi=E[i],E[i+1]; ac=acc(np.array([(lo+hi)/2]),[a],[cl])[0]; k=len(z); kc=(z.dca_source_mm<30).sum(); W=z.w.mean() if k else np.nan
        for sel,m in (('all',np.ones(k,bool)),('own',z.own.to_numpy()),('capsule',(z.dca_source_mm<30).to_numpy()),('own_capsule',(z.own&(z.dca_source_mm<30)).to_numpy())):
            s=z.w[m]; r=s.sum()/prot/(hi-lo); e=np.sqrt((s**2).sum())/prot/(hi-lo); no=ow.get(lo,0); R.append(dict(arm=a,cls=cl,sel=sel,lo=lo,hi=hi,n=int(m.sum()),live=1/W if k else np.nan,acc=ac,rate_live=r,err=e,rate=r/ac if ac>.02 else np.nan,erate=e/ac if ac>.02 else np.nan,own_trig=no,per_own=m.sum()/max(no,1),per_own_acc=m.sum()/max(no,1)/ac if ac>.02 else np.nan,pulses=n0,protons=prot))
R=pd.DataFrame(R); R.to_csv('rate.csv',index=False)
for sel in ('all','own_capsule'):
    p=R[(R.sel==sel)&(R.hi<=30)].pivot(index='lo',columns=['arm','cls'],values=['n','rate_live','rate','erate','per_own','per_own_acc'])
    for a in 'AC':
        o=pd.DataFrame({'n_d':p['n'][a].ded,'n_p':p['n'][a].par,'live_only_d/p':p.rate_live[a].ded/p.rate_live[a].par,'rate_d':p.rate[a].ded,'rate_p':p.rate[a].par,'d/p':p.rate[a].ded/p.rate[a].par}); o['err']=o['d/p']*np.hypot(p.erate[a].ded/p.rate[a].ded,p.erate[a].par/p.rate[a].par); o['own d/p raw']=p.per_own[a].ded/p.per_own[a].par; o['own d/p']=p.per_own_acc[a].ded/p.per_own_acc[a].par; o['trk/own p']=p.per_own_acc[a].par; print(sel,a); print(o.round(3).to_string())
