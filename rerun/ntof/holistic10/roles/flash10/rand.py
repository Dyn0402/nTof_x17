"""rand.py -- random triggers within 30 ms after the flash (runs 42, 45: 3He; run 19: none): charge in the DREAM window (1.92 us, no zero suppression, hits above 5 sigma) per chamber against time after the flash.
flash event = >60 % of the channels of the chamber hit; time = trigger time - time of the last flash event. -> rand.parquet (one row per event and chamber)"""
import uproot,glob,numpy as np,pandas as pd,os
FE={'D':(1,2),'A':(3,4),'B':(5,6),'C':(7,8)}; O=[]
for f in sorted(glob.glob('raw/*.root')):
    t=uproot.open(f)['hits'].arrays(['eventId','trigger_timestamp_ns','channel','amplitude','integral','feu','saturated','time','time_over_threshold'],library='np'); n=os.path.basename(f)[:-5]
    m=(t['time_over_threshold']>=150)|(t['saturated']); evall=t['eventId'].astype(int); lo,hi=evall.min(),evall.max(); tsall=t['trigger_timestamp_ns'].astype(float)/1e6; t={k:v[m] for k,v in t.items()}; ev=t['eventId'].astype(int); fe=t['feu']; ch=t['channel'].astype(int); N=hi-lo+1
    ts=np.zeros(N); np.maximum.at(ts,evall-lo,tsall)
    seen=ts>0; nh=np.bincount(ev-lo,minlength=N); sat=np.bincount(ev-lo,weights=t['saturated'],minlength=N); fl=(sat>500); T=ts[fl]; print(n,'events',N,'with hits',seen.sum(),'flash-like',fl.sum(),'median hits of others',np.median(nh[seen&~fl]),'flash spacing ms',np.percentile(np.diff(T),[5,50,95]).round(1))
    i=np.searchsorted(np.where(fl)[0],np.arange(N))-1; d=np.where(i>=0,ts-T[np.clip(i,0,None)],np.nan); d[fl]=0
    for a,fs in FE.items():
        r=dict(run=n,det=a,ev=np.arange(N)+lo,dt=d,flash=fl,seen=seen)
        for v,x in zip(fs,'uv'):
            k=(fe==v); occ=np.bincount(ch[k&~fl[ev-lo]],minlength=512)/max((~fl).sum(),1); bad=occ>max(5*np.median(occ),.05); bad|=False
            k&=~bad[ch]; e=ev[k]-lo; c=ch[k]; q=t['integral'][k]; am=t['amplitude'][k]
            r['n'+x]=np.bincount(e,minlength=N); r['q'+x]=np.bincount(e,weights=q,minlength=N); r['bad'+x]=bad.sum()
            # clusters: adjacent strips (gap <= 2), at least 4 strips
            o=np.lexsort((c,e)); e,c,q,am=e[o],c[o],q[o],am[o]; new=np.r_[True,(e[1:]!=e[:-1])|(c[1:]-c[:-1]>3)]; g=np.cumsum(new)-1; ns=np.bincount(g); u=np.r_[True,(e[1:]!=e[:-1])|(c[1:]!=c[:-1])]; ns=np.bincount(g,weights=u); qs=np.bincount(g,weights=q); mx=np.zeros(len(ns)); np.maximum.at(mx,g,am); ge=e[new]
            good=(ns>=4)&(mx>60); r['c'+x]=np.bincount(ge[good],minlength=N); r['cq'+x]=np.bincount(ge[good],weights=qs[good],minlength=N)
        O.append(pd.DataFrame(r))
O=pd.concat(O); O.to_parquet('rand.parquet')
