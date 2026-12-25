"""Q2 outer lever: width of the transition between neighbouring wall groups for tracks extrapolated from the chamber, versus plastic energy (>= 25 ms)."""
import pandas as pd,numpy as np
from scipy.optimize import curve_fit; from scipy.special import erf
M=pd.read_parquet('trkscint.parquet',columns=['arm','x_local','tanx','wg','Epl','t_since_flash_ns','wmax','bar']); M=M[(M.t_since_flash_ns>25e6)&(M.wmax>0)&(M.x_local.abs()<180)]; out=[]
f=lambda x,m,s,a,b:a+(b-a)*.5*(1+erf((x-m)/s/2**.5))
for a in 'AC':
    d=M[M.arm==a]
    best=None
    for L in range(40,220,10):
        u=d.x_local+L*d.tanx; g=pd.DataFrame(dict(u=u,g=d.wg)); v=g.groupby('g').u.var().mean()
        if best is None or v<best[0]: best=(v,L)
    L=92.4; u=(d.x_local+L*d.tanx).to_numpy(); print(a,'lever that minimises the spread inside a group',L,'mm; medians',d.assign(u=u).groupby('wg').u.median().round(1).to_dict())
    med=d.assign(u=u).groupby('wg').u.median(); o=np.sign(med.iloc[-1]-med.iloc[0])
    for lo,hi in ((2.9,3.4),(3.4,4),(4,5),(5,6.5),(6.5,10)):
        r=[]
        for k in (0,1,2):
            m=d.wg.isin([k,k+1])&d.Epl.between(lo,hi); x=o*u[m]; y=(d.wg[m]==k+1).to_numpy(float); c=o*(med[k]+med[k+1])/2; q=abs(x-c)<60; x,y=x[q],y[q]; bins=np.linspace(c-60,c+60,41); i=np.digitize(x,bins); xx=np.array([x[i==j].mean() for j in range(1,41)]); yy=np.array([y[i==j].mean() for j in range(1,41)]); n=np.array([(i==j).sum() for j in range(1,41)])
            p,cv=curve_fit(f,xx,yy,(c,10,.02,.98),sigma=np.sqrt(np.maximum(yy*(1-yy),.002)/n)); r.append((abs(p[1]),cv[1,1]**.5))
        r=np.array(r); out.append(dict(arm=a,Elo=lo,Ehi=hi,sigma_mm=r[:,0].mean(),err=np.sqrt((r[:,1]**2).sum())/3,spread=r[:,0].std()))
O=pd.DataFrame(out); print(O.round(2).to_string()); O.to_csv('outer.csv',index=False)
