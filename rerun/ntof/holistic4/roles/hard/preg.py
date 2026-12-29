"""preg.py -- G4: P(wall | bar 3-8 MeV) by region and by volume, three targets together; wall threshold in true energy chosen to give the smeared result (.178 for 3He) -> preg.csv"""
from lib import *; import collections
REG=['target','chamber','wall','plastic','liquid','frame','floor','hall']; X=[dict(np.load(H3+f'ref3/room2/full_{s}.npz',allow_pickle=True)) for s in('npn','nph','b4n')]
x=X[1]; q=(x['e']>3)&(x['e']<8)
for th in(.2,.25,.3,.35,.4): print(th,round((x['w']*(q&(x['gm']>th))).sum()/(x['w']*q).sum(),3))
TH=.3; R=[]; V=collections.defaultdict(lambda:np.zeros(3))
for s,x in zip(('none','3He','B4C'),X):
    q=(x['e']>3)&(x['e']<8)
    for r in range(8):
        k=q&(x['reg']==r); w=x['w'][k]; g=x['gm'][k]>TH; 
        if w.sum()>0: R.append(dict(s=s,reg=REG[r],n=w.sum(),P=(w*g).sum()/w.sum(),e=((w*g)**2).sum()**.5/w.sum()))
    for i,n in enumerate(x['names']):
        k=q&(x['nm']==i)&(x['reg']>=0)
        if k.any(): w=x['w'][k]; g=x['gm'][k]>TH; V[REG[int(x['reg'][k][0])]+' '+n.split('.')[0][:34]]+=np.array([w.sum(),(w*g).sum(),((w*g)**2).sum()])
r=pd.DataFrame(R); r.to_csv('preg.csv',index=False); print(r.pivot(index='reg',columns='s',values=['n','P','e']).round(3).to_string())
for n,v in sorted(V.items(),key=lambda u:-u[1][0])[:28]: print(n.ljust(44),round(v[0],1),'P %.3f+-%.3f'%(v[1]/v[0],v[2]**.5/v[0]))
