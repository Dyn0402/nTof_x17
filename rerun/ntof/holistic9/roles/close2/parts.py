"""parts.py -- share of real / unrelated second tracks against time with the time method (|dt|<120 ns minus .94 x 240-480 ns), calibrated at 40-76 ms -> parts.csv; figures"""
import pandas as pd,numpy as np,os
H=os.path.dirname(os.path.abspath(__file__))+'/'; E=np.array([8,10,12,14,16,18,20,22.5,25,30,35,40,45,50,55,60,67,74.]); U={'A':.065,'C':.047}; d=pd.read_parquet(H+'early_tracks.parquet',columns=['arm','own','ms','tag','event_id']); d=d[d.own&(d.ms>=8)].drop_duplicates(['arm','tag','event_id']); R=[]
for a in 'AC':
    p=pd.read_parquet(H+f'pairs_early_{a}.parquet'); p=p[p.ms>=8]; D=abs(p['dt']); g=d[d.arm==a]; h=lambda x:np.histogram(x,E)[0]; N,c,s,n=h(g.ms),h(p.ms[D<120]),h(p.ms[D.between(240,480)]),h(p.ms); L,LN=p.ms.between(40,76),g.ms.between(40,76).sum(); r=((L&(D<120)).sum()-.94*(L&D.between(240,480)).sum())/LN/(L.sum()/LN-U[a]/100)
    for i in range(len(N)): re=100*(c[i]-.94*s[i])/N[i]/r; R.append(dict(arm=a,lo=E[i],hi=E[i+1],N=N[i],total=100*n[i]/N[i],real=re,e_real=100*np.hypot(np.sqrt(c[i]+.94**2*s[i])/N[i]/r,.03*re/100),unrel=100*n[i]/N[i]-re))
o=pd.DataFrame(R); o.to_csv(H+'parts.csv',index=False); print(o[o.lo<20].round(2).to_string())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
z=pd.read_csv(H+'separation2.csv'); z=z[(z.cut==.85)&(z.births=='w1')]; g=pd.read_csv(H+'../page5/separation.csv'); f,ax=plt.subplots(1,2,figsize=(10,4),sharey=True)
for x,a in zip(ax,'AC'):
    t=z[z.arm==a]; w=(t.hi-t.lo)/10; m=(t.lo+t.hi)/2; ed=np.r_[t.lo,400]; q=g[g.arm==a]; x.stairs((t.exp+t.exp_err)/w,ed,baseline=(t.exp-t.exp_err)/w,fill=True,color='#b9d0ea',label='simulation'); x.stairs(q.exp.to_numpy()/w.to_numpy(),ed,color='#888',ls=':',label='simulation, first version'); x.errorbar(m,t.data/w,t.data_err/w,(t.hi-t.lo)/2,fmt='o',color='k',ms=4,label='data'); x.set(title=f'chamber {a}',xlabel='distance between the two tracks [mm]')
ax[0].set_ylabel('per 100,000 events and 10 mm'); ax[0].legend(frameon=False); f.tight_layout(); f.savefig(H+'fig_distance.png',dpi=140)
s=pd.read_csv(H+'../page5/share.csv'); f,ax=plt.subplots(1,2,figsize=(10,4),sharey=True)
for x,a in zip(ax,'AC'):
    t=o[o.arm==a]; q=s[s.arm==a]; m=(t.lo+t.hi)/2; x.errorbar(m+.3,q.real,q.e_real,fmt='s',mfc='w',color='#999',ms=4,label='unrelated rate from triggers of B or D'); x.errorbar(m,t.real,t.e_real,fmt='o',color='#2a6fbb',ms=4,label='from the time difference of the two tracks'); x.set(title=f'chamber {a}',xlabel='time since the flash [ms]',ylim=(0,1),xlim=(7,40))
ax[0].set_ylabel('second tracks of the same event [%]'); ax[0].legend(frameon=False); f.tight_layout(); f.savefig(H+'fig_early.png',dpi=140)
