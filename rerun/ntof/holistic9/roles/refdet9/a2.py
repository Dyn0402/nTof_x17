"""a2: own time-difference method: windows (<100, 300-600 ns); shares early, C-A, per capture event with three subtractions"""
import pandas as pd,numpy as np
d=pd.read_parquet('cl/early_tracks.parquet'); d=d[(d.ms>=8)&d.own]; d['pl']=d.point_like.fillna(False).astype(bool); E=[8,10,12,25,40,76]; R={}
for a in 'AC':
    g=d[d.arm==a]; N=np.histogram(g.drop_duplicates(['tag','event_id']).ms,E)[0]; g=g[~g.pl]; n=g.groupby(['tag','event_id']).ms.transform('size'); p=g[n==2].sort_values(['tag','event_id']); t=p.t_arr_ns.to_numpy().reshape(-1,2); ms=p.ms.to_numpy()[::2]; dt=abs(t[:,0]-t[:,1]); k=np.isfinite(dt); dt,ms=dt[k],ms[k]
    for W,(s0,s1) in ((100,(300,600)),(120,(240,480)),(150,(200,400)),(80,(150,300))):
        # triangular fall of accidental dt: own mixing of singles from different events with same class
        o=g[n==1].t_arr_ns.dropna(); 
        c=np.histogram(ms[dt<W],E)[0]; s=np.histogram(ms[(dt>s0)&(dt<s1)],E)[0]; q=.94*W/(s1-s0)*2/1/2; r=(c-q*s)/N; e=np.sqrt(c+q*q*s)/N; tot=np.histogram(ms,E)[0]/N; eff=r[4]/(tot[4]); R[a,W]=(100*r,100*e); print(a,W,s0,s1,'in-window share %',(100*r).round(3),(100*e).round(3),'ratio 8-10 / 40-76: %.2f +- %.2f'%(r[0]/r[4],r[0]/r[4]*np.hypot(e[0]/r[0],e[4]/r[4])))
for W in (80,100,120,150):
    f={'A':.88,'C':.70}; g_=lambda a:R[a,W][0][0]/f[a] if W==120 else R[a,W][0][0]/R[a,W][0][4]*R[a,120][0][4]/f[a]; print(W,'8-10 ms A %.2f C %.2f C-A %.2f'%(g_('A'),g_('C'),g_('C')-g_('A')))
c=pd.read_csv('../close2/capt.csv'); 
for k in ('real_silent','real_time'):
    z=c[(c.lo==8)&(c.hi==12)]; r=z['ratio_'+k].to_numpy(); e=z['er_'+k].to_numpy(); print(k,'A,C',r.round(2),e.round(2),'weighted %.2f+-%.2f'%((r/e**2).sum()/(1/e**2).sum(),(1/e**2).sum()**-.5),'chi2 A=C %.1f'%((r[0]-r[1])**2/(e**2).sum()))
