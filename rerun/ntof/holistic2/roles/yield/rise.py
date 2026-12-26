"""rise.py -- triggers per proton by epoch and time window, with the plastic cut moved with the measured gain of each arm and epoch (cut = 1.2 x edge x gain), beam-off cosmics subtracted. -> rise.csv"""
import sys,os; O=os.getcwd(); sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/yields'); os.chdir(sys.path[0]); import numpy as np,pandas as pd,json,combo; T,S,B=combo.load(); g=pd.read_csv('drift.csv'); os.chdir(O)
EP=[('22-26 Jul',224540,224570),('27-28 Jul',224572,224586),('28-30 Jul',224597,224606),('30 Jul-1 Aug',224614,224636),('1-4 Aug',224640,224662),('4-6 Aug',224664,224672),('7-10 Aug',224700,224715)]; ARM='ABCD'; WT=np.array([29.,37.,40.,40.]); PT=np.array([119.6,141.8,159.6,136.6]); W=[1,2,4,8,12,20,30,40,79]
C=pd.read_parquet('cos.parquet'); live=json.load(open('expo.json'))['cos_live_ms']; ca=C.arm.to_numpy(); cw=C[['s0','s1','s2','s3']].to_numpy().max(1)>=WT[ca]; cp=C[['p1','p2']].to_numpy().max(1)/PT[ca]; rows=[]
for n,l,h in EP:
    b=B[B.run.between(l,h)]; Q=b.q.sum(); nb=len(b); t=T[T.run.between(l,h)]; s=S[S.run.between(l,h)]; r=dict(ep=n,Q=Q); r0=dict(r)
    for i,a in enumerate(ARM):
        gg=g[(g.ep==n)&(g.arm==a)].gain.iloc[0]; cut=1.2*gg; f=lambda d,c:np.histogram(d.t[(d.arm==i)&(d.pe>=c)],W)[0]
        cr=(cw&(ca==i)&(cp>=cut)).sum()/live; y=f(t,cut)-f(s,cut)-cr*np.diff(W)*nb; e=np.sqrt(f(t,cut)+f(s,cut))
        for j in range(len(W)-1): rows.append(dict(ep=n,arm=a,w=f'{W[j]}-{W[j+1]}',y=y[j]/Q,e=e[j]/Q))
R=pd.DataFrame(rows); R.to_csv('rise.csv',index=False); eps=[e[0] for e in EP]; ws=[f'{W[j]}-{W[j+1]}' for j in range(len(W)-1)]
def sh(d): p=d.groupby(['ep','w']).agg(y=('y','sum'),e=('e',lambda x:np.sqrt((x**2).sum()))).reset_index(); Y=p.pivot(index='ep',columns='w',values='y').loc[eps,ws]; E=p.pivot(index='ep',columns='w',values='e').loc[eps,ws]; ref=Y.loc[eps[4:]].mean(); print((Y/ref).round(3).to_string()); print('  stat err',(E/ref).mean().round(3).tolist())
print('all arms, relative to the mean of the three August epochs'); sh(R)
for a in ARM: print('arm',a); sh(R[R.arm==a])
