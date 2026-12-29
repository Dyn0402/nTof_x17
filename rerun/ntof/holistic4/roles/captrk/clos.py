"""clos.py -- the same 12B pairs through geant's digitiser run and through mine (other seeds, other overlay trigger): efficiency must agree"""
from eff2 import *
D=[]
for a in 'AC':
    s=pd.read_parquet(G+f'sel_{a}.parquet'); s['key0']=s.key; m=pd.read_parquet(f'dig/outcl/{a}_000.parquet'); g=pd.concat([pd.read_parquet(f) for f in glob.glob(G+f'out/{a}_*.parquet')]); g=g[g.key.isin(m.key)]; x=pd.read_parquet(G+f'steps_{a}.parquet',columns=['key','trackID','u','v','w'],filters=[('key','in',list(m.key))]); A,B=events(m,x,s,a).set_index('key'),events(g,x,s,a).set_index('key').loc[lambda d:d.index]; B=B.loc[A.index]; d=A.y-B.y; D.append(d); print(a,len(A),'mine %.3f geant %.3f difference %.3f +- %.3f; first found %.3f %.3f; errors %d'%(A.y.mean(),B.y.mean(),d.mean(),d.std()/len(d)**.5,A.f1.mean(),B.f1.mean(),m.error.notna().sum()))
d=pd.concat(D); print('A+C difference %.3f +- %.3f'%(d.mean(),d.std()/len(d)**.5))
