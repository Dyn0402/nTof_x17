"""live.py -- live fraction from the raw pulses: emulated own-code wall x plastic triggers against recorded triggers, per intensity class, against w_live of denominators()"""
from cm import *; import pandas as pd,numpy as np,json
from sept26_prelim_analysis import pass1_tracks as P
F=json.load(open(REPO+'/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']; MV=np.zeros((12,9))
for i,t in enumerate([a+b for a in('WAL','PSS') for b in 'ABCD']):
    for k,v in F[t].items(): MV[i,int(k)]=v
WE=[26.,35,38,37]; PE=[112.,136,151,130]; E=np.array([8,12,16,20,26,35,50,74.]); R=[]
for key in pd.read_csv('pick.csv').key:
    if key.startswith('run_79'): continue
    p=pd.read_parquet(f'raw/{key}.psa.parquet'); p=p[p.det<8]; p['mv']=p.amp*MV[p.det.to_numpy(),p.detn.to_numpy()]; p['t']=p.tof-p.tflash; p=p[(p.t>7.9e6)&(p.t<74.1e6)&(p.mv>np.where(p.det<4,5,60))]
    T=pd.read_parquet(TR+f'triggers_{key}.parquet',columns=['ntof_run','bunch','intensity_e10','is_flash','t_since_flash_ns','in_bunch']); n=int(pd.read_csv('pick.csv').set_index('key').ntof_run[key]); T=T[T.in_bunch&(T.ntof_run==n)&~T.is_flash&(T.intensity_e10>50)]
    for b,g in p.groupby('BunchNumber'):
        q=T[T.bunch==b]
        if len(q)<5: continue
        times=[]
        for a in range(4):
            L=g[g.det==4+a]; L=L[L.mv>PE[a]].t.to_numpy()
            for w in range(4):
                s=g[(g.det==a)&((g.detn-1)//2==w)].sort_values('t'); t,m=s.t.to_numpy(),s.mv.to_numpy()
                if not len(t): continue
                i,j=np.searchsorted(t,L-15),np.searchsorted(t,L+15); c=np.r_[0,np.cumsum(m)]; times.append(L[(c[j]-c[i])>WE[a]])
        t=np.sort(np.concatenate(times)); t=t[np.r_[True,np.diff(t)>200]] if len(t) else t
        R.append(dict(key=key,cls='ded' if q.intensity_e10.iloc[0]>=600 else 'par',**{f'e{i}':v for i,v in enumerate(np.histogram(t/1e6,E)[0])},**{f'r{i}':v for i,v in enumerate(np.histogram(q.t_since_flash_ns/1e6,E)[0])}))
R=pd.DataFrame(R); R.to_csv('live15.csv',index=False); k=len(E)-1
for c in('ded','par'):
    g=R[R.cls==c]; e,r=g[[f'e{i}' for i in range(k)]].sum().to_numpy(float),g[[f'r{i}' for i in range(k)]].sum().to_numpy(float); w=P.denominators(E,intensity_class=c,runs=[116]).w_live.to_numpy(); x=r/e; print(c,'bunches',len(g),'raw live',np.round(x,3),'table',np.round(w,3),'ratio (norm last)',np.round(x/w/(x[-1]/w[-1]),3),'+-',np.round(np.sqrt(1/e+1/r)*np.sqrt(1-np.minimum(x,.99)*.9),3))
