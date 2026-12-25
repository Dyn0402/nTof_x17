"""12B sim against late triggers (slims >= 40 ms, no track) minus cosmics (beam-off, share from 24 Hz / rate).  Offline cut P>=3.3, W>=0.32 MeV. Truncated-mean scale per bar, shape ratios."""
from lib import *
import sys
S,n=sim('b12m'); S=add(S); print('12B decays',n,'hw',S.hw.sum())
c=add(data(OFF)); c=c[c.hw]; D=[]
for f in sorted(glob.glob('slimtrg/*.parquet')):
    if int(f.split('_')[1])<84: continue
    x=pd.read_parquet(f); x=x[x.t>=40]; x['run']=int(f.split('_')[1]); D.append(x)
D=pd.concat(D,ignore_index=True); a=D.arm.to_numpy()
for i in range(4): D[f'E{i}']=D[f'g{i}']/W[a]
D['P1'],D['P2']=D.p1/K[a,0],D.p2/K[a,1]; D['hw']=(D[[f'g{i}' for i in range(4)]].max(axis=1)>=WT[a])&(D[['p1','p2']].max(axis=1)>=PT[a]); D=add(D[D.hw].copy()); D.to_parquet('late40.parquet')
COS=.052  # cosmic share of hw triggers at 40-76 ms, 24 Hz / ~470 Hz mean; refined below from rates
print('late triggers',D.groupby('arm').size().to_dict()); e=np.array([3.3,3.6,4,4.4,4.8,5.2,5.6,6,6.5,7,7.7,8.5,9.5,11,13.4,20])
for a in range(4):
    for b in (1,2):
        d=D[(D.arm==a)&(D.bar==b)&(D.Wm>=.32)]; s=S[(S.arm==a)&(S.bar==b)&(S.Wm>=.32)&S.hw]; k=c[(c.arm==a)&(c.bar==b)&(c.Wm>=.32)]
        h=np.histogram(d.P,e)[0].astype(float); ch=np.histogram(k.P,e)[0]*COS*(D.arm==a).sum()/ (c.arm==a).sum(); h0=h.copy(); h-=ch; sh=np.histogram(s.P,e)[0].astype(float)
        # scale fit: sim energies x f, chi2 on shape 3.3-9.5
        best=min(((np.sum(((h[:12]-q[:12]*h[:12].sum()/q[:12].sum())**2)/(h0[:12]+(.02*h[:12])**2+q[:12]*(h[:12].sum()/q[:12].sum())**2)),f,q) for f in np.arange(.85,1.3,.01) for q in [np.histogram(s.P*f,e)[0].astype(float)]),key=lambda x:x[0])
        r0=h/h.sum()/(sh/sh.sum()); r1=h/h[:12].sum()/(best[2]/best[2][:12].sum()); print(ARM[a],b,'N',int(h.sum()),len(s),'scale %.2f chi2 %.0f/10'%(best[1],best[0]),'\n   data/sim s=1',r0.round(2),'\n   data/sim fit',r1.round(2),'\n   cosmic/data',(ch/h0).round(3))
