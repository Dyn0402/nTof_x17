"""wallfit.py -- wall groups: late tracks against Geant4 12B without the sheet, free scale and width (Pearson photon term a, constant b=.05), even / odd runs; D4 only runs <= 132. -> wallfit.csv"""
from sl import *; from trk import simtr; import rfit as F; from scipy.optimize import minimize
L=pd.read_parquet('/media/dylan/data/x17/holistic2/escale/lt.parquet'); L=L[(L.ms>=40)&(L.ms<74)&(abs(L.tanx)<.5)&(abs(L.tany)<.5)]; M=simtr(); RK=pd.read_csv('resp_2_K.csv').set_index('bar'); R=[]
for a in ARM:
    m=M[M.arm==G4[a]]; b=[a+'1',a+'2']; rng=np.random.default_rng(2); P=np.tile(m[['pL','pR']].to_numpy(float),(6,1)); W=np.tile(m[['g0','g1','g2','g3']].to_numpy(float),(6,1)); ps=np.stack([F.f(S._pearson(P[:,j]*S.LE,rng.normal(size=len(P)),RK.a[b[j]],RK.b[b[j]]),(RK.k[b[j]],RK.c[b[j]],RK.L0[b[j]]),'K')*(P[:,j]>0) for j in(0,1)],1); lp=np.array([EDG[x] for x in b])*1.05; ok=(ps>lp).any(1); d=L[L.arm==a]; d=d[(d[['p1','p2']].to_numpy()>lp).any(1)]; wd=d[['s0','s1','s2','s3']].to_numpy(float); z=rng.normal(size=len(P))
    for g in range(4):
        n=f'{a}{g+1}'; k=S.W.k[n]; e=W[ok&(W.argmax(1)==g),g]; zz=z[ok&(W.argmax(1)==g)]; lo=1.12*(S.edge('W'+n)); ed=np.linspace(lo,1.3*k,38)
        for h in(0,1):
            q=(wd.argmax(1)==g)&(d.run.to_numpy()%2==h)&((d.run.to_numpy()<=132) if n=='D4' else True); y=np.histogram(wd[q,g],ed)[0].astype(float)
            if y.sum()<1500: continue
            def f(p,full=0):
                if not .5<p[0]<1.5 or not 0<=p[1]<.4: return 1e9
                x=np.histogram(p[0]*k*S._pearson(e,zz,p[1],.05),ed)[0]/6.; N=y.sum()/x.sum(); return ((y-N*x)**2/(np.maximum(y,3)+N*N*x+(.03*y)**2)).sum()
            r=min((minimize(f,s,method='Nelder-Mead',options=dict(initial_simplex=[s,[s[0]*1.05,s[1]],[s[0],s[1]+.03]],xatol=1e-3,fatol=.05)) for s in([.95,.05],[.9,.1],[1.,.08])),key=lambda r:r.fun); gr=np.linspace(-.03,.03,9); cu=np.polyfit(gr,[f([r.x[0]*(1+t),r.x[1]]) for t in gr],2)[0]
            R.append(dict(grp=n,half=h,n=int(y.sum()),scale=r.x[0],err=cu**-.5 if cu>0 else np.nan,a=r.x[1],a_table=S.W.a[n],w500=np.hypot(r.x[1]/.5**.5,.05),w500_table=np.hypot(S.W.a[n]/.5**.5,.05),chi2=r.fun,chi2_table=f([1.,S.W.a[n]]),nb=35,k_new=k*r.x[0],k478=S.W.k478[n],kmu=S.W.kmu[n]))
R=pd.DataFrame(R); R.to_csv('wallfit.csv',index=False); print(R.round(3).to_string()); print(R.assign(arm=R.grp.str[0]).groupby(['arm','half'])[['scale','w500','w500_table']].mean().round(3).to_string())
