"""rawana.py -- late P(wall|plastic 3-9) with raw tof, stored tflash per tree entry, and one flash time per bunch (median over channels), windows 5-40 ns around the run median of each channel; spread of tflash over bunches -> raw.csv"""
import numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as S
def big(ks,mv,x,wd):
    lo=np.searchsorted(ks,x-wd); hi=np.searchsorted(ks,x+wd); o=np.zeros(len(x))
    for z in range(8): ok=lo+z<hi; j=np.minimum(lo+z,len(ks)-1); m=ok&(mv[j]>o); o[m]=mv[j][m]
    return o
R=[]
for r in(224606,224625,224661):
    d=pd.read_parquet(f'raw_{r}.parquet'); f=d.groupby(['bunch','det','detn']).tflash.agg(['median','std']); u=f['median'].unstack(['det','detn']); j=u.sub(u.median(1),axis=0); j=j-j.median(); print(r,'tflash spread per channel over bunches (68 % half width, ns): median over channels',np.round(((j.quantile(.84)-j.quantile(.16))/2).median(),2),' common part',round((u.median(1).quantile(.84)-u.median(1).quantile(.16))/2,1),'inside one bunch and channel',f['std'].max())
    d['tb']=d.bunch.map(u.median(1))
    for nm,t in dict(raw=d.tof,stored=d.tof-d.tflash,one_per_bunch=d.tof-d.tb).items():
        k=d.bunch.astype('f8')*1e9+t
        for w in(5,8,12,20,40): R.append([r,nm,w,0,0])
        for a in range(4):
            A='ABCD'[a]; PL=[]
            for b in(1,2): m=(d.det==a+4)&(d.detn==b); o=np.argsort(k[m].to_numpy()); PL.append((k[m].to_numpy()[o],S.plastic_MeV(d.mV[m].to_numpy(float),f'{A}{b}')[0][o],(d.tof-d.tflash)[m].to_numpy()[o]))
            WL={e:(lambda m:(lambda o:(k[m].to_numpy()[o],d.mV[m].to_numpy(float)[o]))(np.argsort(k[m].to_numpy())))((d.det==a)&(d.detn==e)) for e in range(1,9)}
            for b in(0,1):
                x,E,t0=PL[b]; s=(E>3)&(E<9)&(t0>4.2e7)&(t0<7.9e7); s&=E>=big(PL[1-b][0],PL[1-b][1],x,45); x=x[s]; c={}
                for e,(ks,m) in WL.items(): q=ks[m>20]; i=np.clip(np.searchsorted(q,x),1,len(q)-1); dt=np.r_[q[i]-x,q[i-1]-x]; c[e]=np.median(dt[np.abs(dt)<60])
                for w in(5,8,12,20,40):
                    h=np.zeros(len(x),bool)
                    for g in range(4): u1,u2=[big(*WL[2*g+q],x+c[2*g+q],w) for q in(1,2)]; h|=(u1>0)&(u2>0)&(u1+u2>S.edge(f'W{A}{g+1}'))
                    for z in R:
                        if z[:3]==[r,nm,w]: z[3]+=h.sum(); z[4]+=len(x)
R=pd.DataFrame(R,columns=['run','time','W','h','n']); R['P']=R.h/R.n; R.to_csv('raw.csv',index=False); print(R.pivot_table(index=['run','time'],columns='W',values='P').round(3)); g=R.groupby(['time','W'])[['h','n']].sum(); print((g.h/g.n).unstack().round(4),g.n.max())
