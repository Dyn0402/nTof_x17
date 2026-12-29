"""own prediction of A-C pairs, 8-26 ms, from 26-76 ms; region 129.1-164.5 deg, vertex < 20 mm"""
import pandas as pd,numpy as np; from scipy.stats import fisher_exact
o=pd.concat([pd.read_parquet(f'obs_{i}.parquet') for i in (0,1)],ignore_index=True); o['s']=np.digitize(o.ms,[12,26]); o=o[~o.bad1&~o.bad2&(o.pair=='AC')]; d=o[~o.off]; c=o[o.off]
LV=np.array([224.811,1986.057,11017.497]); LF=[.2169,.5475,.8504]; tau=29.14; W=[(8,12),(12,26),(26,76)]; I=np.array([tau*(np.exp(-a/tau)-np.exp(-b/tau))*f for (a,b),f in zip(W,LF)]); 
K=pd.concat([pd.read_csv(f'den_{i}.csv') for i in (0,1)]).groupby(['arm','s']).n.sum().unstack().loc[['A','C']].sum().to_numpy(); EF=np.array([.90,.985,1.]); g=np.random.default_rng(3); BO=52.9*3600
R=(I[:2]*EF[:2]).sum()/I[2]; KR=K[:2].sum()/K[2]; print('12B early/late with live time %.3f (without efficiency %.3f), all tracked own triggers early/late %.3f'%(R,I[:2].sum()/I[2],KR))
f12=[I[0]*EF[0]/I[2]*K[2]*.96/K[0],I[1]*EF[1]/I[2]*K[2]*.96/K[1]]; print('12B share of tracked own triggers 8-12, 12-26 ms from the late tracks',np.round(f12,3))
def cnt(reg,a,b):
    m=(lambda q:(q.vax<20) if reg=='sig' else q.vax.between(30,60)); z=d[m(d)&(d.open>a)&(d.open<=b)]; zc=(m(c)&(c.open>a)&(c.open<=b)).sum()
    f=lambda e:dict(n=int(z.prompt[(z.s<2)==e].sum()),ran=z.nrand[(z.s<2)==e].sum()*16/450,cos=zc*(LV[:2].sum() if e else LV[2])/BO); return f(True),f(False)
AL={('sig',0):(5.60,.64),('sig',1):(3.0,.35),('sb',0):(10.5,1.2),('sb',1):(7.,.8)}   # Al cascade (early.csv, almix), early and late
def toy(n,k=200000): return g.gamma(n+.5,1,k)
rs=[]; X={}
for reg in ('sig','sb'):
    for i,(a,b) in enumerate(((129.1,164.5),(164.5,180.))): X[reg,i]=cnt(reg,a,b); print(reg,a,b,'early',X[reg,i][0],'late',X[reg,i][1])
net=lambda x,al,t:t-x['ran']-x['cos']-al
for reg,i in (('sig',0),('sig',1),('sb',0)):
    E,L=X[reg,i]; ae,al=AL[reg,i]; lt=toy(L['n']); nl=net(L,al,lt); b=E['ran']+E['cos']; es,ls=X['sb',1]; S=net(es,AL['sb',1][0],toy(es['n']))/net(ls,AL['sb',1][1],toy(ls['n'])); u=np.clip(1+.5*g.normal(size=len(lt)),0,None)
    for nm,m in (('12B only',nl*R+b),('12B + captures by single tracks, no Al pairs',nl*KR+b),('same + Al pairs',nl*KR+b+ae*u),('side band >164.5 scale, no Al pairs',nl*S+b),('same + Al pairs',nl*S+b+ae*u)):
        m=np.clip(m,.01,None); p=(g.poisson(m)<=E['n']).mean(); rs.append(dict(region=reg+('129-164.5' if i==0 else '>164.5'),model=nm,seen=E['n'],expected=round(m.mean(),1),err=round(m.std(),1),p_low=round(p,4),p_high=round((g.poisson(m)>=E['n']).mean(),4)))
T=pd.DataFrame(rs); T.to_csv('pred.csv',index=False); print(T.to_string())
print('scale from side band %.2f'%S.mean()); print('Fisher',fisher_exact([[X['sig',0][0]['n'],X['sig',1][0]['n']],[X['sig',0][1]['n'],X['sig',1][1]['n']]])[1])
M=pd.read_csv('snap/model2.csv'); q=M[M.win=='26-76']; print('Al terms at 26-76 ms',q[['al','alpair']].sum().sum())
