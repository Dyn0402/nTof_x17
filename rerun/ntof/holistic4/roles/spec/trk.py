"""trk.py -- late single tracks (>26 ms data -> >=34 ms here) with known direction: leading-bar pulse height in bins of path, data (escale lt.parquet) against Geant4 without the sheet (all capsules). Fit per path bin of local scale and Gaussian-like width. -> trk.csv"""
import sys; from sl import *; from scipy.optimize import minimize; from multiprocessing import Pool
S.P=NEW; L=pd.read_parquet('/media/dylan/data/x17/holistic2/escale/lt.parquet'); L=L[L.ms>float(sys.argv[1]) if len(sys.argv)>1 else L.ms>34]; L['path']=np.sqrt(1+L.tanx**2+L.tany**2); PB=[1,1.03,1.07,1.12,1.25]
def simtr():
    f0=HERE+'simtr.parquet'
    if os.path.exists(f0): return pd.read_parquet(f0)
    O=[]
    for tag in('drawn','A2','B2','pubd','meas'):
        for f in sorted(glob.glob(X+f'nosheet/sim/{tag}_[0-9]_tracks.parquet')):
            t=pd.read_parquet(f,columns=['event','arm','full','tu','tv','u','v']); t=t[t.full&(abs(t.tu)<.5)&(abs(t.tv)<.5)]; t=t[t.groupby(['event','arm']).arm.transform('size')==1]; a=pd.read_parquet(f.replace('_tracks','_arms'),columns=['event','arm','pL','pR','g0','g1','g2','g3']); O.append(t.merge(a,on=['event','arm']).assign(tag=tag))
    O=pd.concat(O); O.to_parquet(f0,index=False); return O
if __name__=='__main__':
    M=simtr(); M['path']=np.sqrt(1+M.tu**2+M.tv**2); print(len(L),len(M),(L.path<1.25).mean()); R=[]
    for b in BARS:
        a,i=b[0],int(b[1])-1; o=a+str(2-i); r=np.random.default_rng(1); e0,eo=EDG[b],EDG[o]
        d=L[L.arm==a]; d=d[(d[f'p{i+1}']/e0>d[f'p{2-i}']/eo)]; m=M[M.arm==G4[a]]; u,v=('pL','pR') if i==0 else('pR','pL'); em=S.ED.edge_MeV_e; m=m[(m[u]/em[b]>m[v]/em[o])&(m[u]>.3)]
        for j in range(4):
            for h in(0,1,2):
                dd=d[d.path.between(PB[j],PB[j+1])&((d.run%2==h) if h<2 else True)][f'p{i+1}'].to_numpy(); E=m[m.path.between(PB[j],PB[j+1])][u].to_numpy(float)
                if len(dd)<300: continue
                z=r.normal(size=(8,len(E))); ed=np.linspace(1.15*e0,2.6*S.plastic_mV(4.,b),45) if 1.15*e0<S.plastic_mV(3.,b) else np.linspace(1.12*e0,2.4*S.plastic_mV(4.,b),40); y=np.histogram(dd,ed)[0].astype(float)
                def f(q,full=False):
                    if not .5<q[0]<1.6 or not 0<=q[1]<.5: return 1e9
                    L_=E*S.LE; x=q[0]*S.plastic_mV(4.,b)/4.*np.concatenate([S._pearson(E,zz,q[1]*2.,0.) for zz in z]); mm=np.histogram(x,ed)[0]/8.; N=y.sum()/max(mm.sum(),1); v=np.maximum(y,3)+N*N*mm; return (((y-N*mm)**2/v).sum())     # q1 = width at 4 MeV, photon-like
                best=min((minimize(f,s,method='Nelder-Mead',options=dict(xatol=1e-3,fatol=.05,initial_simplex=[s,[s[0]*1.05,s[1]],[s[0],s[1]+.04]])) for s in([1.,.12],[1.03,.07],[.97,.17])),key=lambda q:q.fun)
                # errors by scan: refit scale at +-; use curvature on a grid
                g=np.linspace(-.05,.05,11); cs=[f([best.x[0]*(1+t),best.x[1]]) for t in g]; cu=np.polyfit(g,cs,2)[0]; g2=np.linspace(-.05,.05,11); cw=[f([best.x[0],max(best.x[1]+t,0)]) for t in g2]; cz=np.polyfit(g2,cw,2)[0]
                R.append(dict(bar=b,path=m[m.path.between(PB[j],PB[j+1])].path.mean(),j=j,half=h,n=len(dd),nsim=len(E),s=best.x[0],es=cu**-.5 if cu>0 else np.nan,w=best.x[1],ew=cz**-.5 if cz>0 else np.nan,chi2=best.fun,nb=len(ed)-3))
    R=pd.DataFrame(R); R.to_csv('trk.csv',index=False); 
    for h in(2,0,1): x=R[R.half==h]; print('half',h); print(pd.concat([x.pivot(index='bar',columns='j',values=k).add_prefix(k) for k in('s','es','w','ew','chi2')],axis=1).round(3).to_string())
