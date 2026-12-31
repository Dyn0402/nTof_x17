import pandas as pd,numpy as np,json
from scipy.optimize import minimize
r=pd.read_parquet('rest3.parquet'); R=pd.read_parquet('mod_all.parquet'); j=pd.read_parquet('cx.parquet'); q=j[(j.m1<.5)&(j.m2<.5)]
print('kinds',R.groupby('kind').w.sum().round(1).to_dict())
B=np.arange(-4.5,7.6,.5); nr=(r.doca<20)&(r.vax<60); rng=np.random.default_rng(1)
core=r.dl[nr&(r.dl.abs()<4)].to_numpy(); 
def K(x): h=np.histogram(x,B)[0]+.02; return h/h.sum()
P=K(rng.choice(core,40000)+rng.normal(0,.25,40000)); g=q.dt.to_numpy(); d=rng.choice(g,60000,p=q.n/q.n.sum()); L0=d+rng.choice(core,60000)+rng.normal(0,.25,60000); L=K(L0); print('late template mean %.2f; share dt>1: %.2f'%(L0.mean(),(d>1).mean()))
def fit(z):
    h=np.histogram(z,B)[0]; f=lambda p:(lambda m:(m-h*np.log(m)).sum())(np.exp(p[0])*P+np.exp(p[1])*L+1e-9); n=max(len(z),1); b=min((minimize(f,[np.log(n*a),np.log(n*(1-a)+.1)],method='Nelder-Mead') for a in (.9,.5)),key=lambda s:s.fun); a,c=np.exp(b.x); m=P*a+L*c; F=np.array([[(u*v/m**2*h).sum() for u in (P,L)] for v in (P,L)]); e=np.sqrt(np.diag(np.linalg.pinv(F))); return a,e[0],c,e[1]
print('kind list',R.kind.unique()); cr=R.kind.astype(str).str.contains('cross|bd|count',case=False); O=[]
def row(nm,k,km): a,ea,c,ec=fit(r.dl[k]); mp,mc=R.w[km&~cr].sum(),R.w[km&cr].sum(); O.append(dict(sel=nm,n=int(k.sum()),prompt=a,eprompt=ea,model_capsule=mp,late=c,elate=ec,model_counters=mc))
hi=r.h1.abs()<1e9
for nm,s in (('all',lambda z:z.doca>-1),('near <20/<60',lambda z:(z.doca<20)&(z.vax<60)),('doca<20 60-150',lambda z:(z.doca<20)&z.vax.between(60,150)),('doca<20 150-350',lambda z:(z.doca<20)&z.vax.between(150,350)),('doca 20-40',lambda z:z.doca.between(20,40)),('doca 40-100',lambda z:z.doca.between(40,100)),('doca>100',lambda z:z.doca>100),('|c1|<45',lambda z:z.c1.abs()<45),('|c1|>45',lambda z:z.c1.abs()>45),('both<45',lambda z:(z.c1.abs()<45)&(z.c2.abs()<45)),('c1<45,c2>45',lambda z:(z.c1.abs()<45)&(z.c2.abs()>45)),('c1>45,c2<45',lambda z:(z.c1.abs()>45)&(z.c2.abs()<45)),('both>45',lambda z:(z.c1.abs()>45)&(z.c2.abs()>45))): row(nm,s(r),s(R))
for p in ('AB','AD','BC','CD'): row(p,r.pair==p,R.pair==p)
print(pd.DataFrame(O).round(1).to_string()); pd.DataFrame(O).round(2).to_csv('tf.csv',index=False)
z=r[(r.dl>1.5)&(r.doca<25)]; X=np.arange(-300,301,75); print('late, doca<25: vertex z rows x cols',len(z)); print(np.histogram2d(z.Vz,z.Vx,[X,X])[0].astype(int))
