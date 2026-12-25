"""mix.py -- which places reproduce 3He topology at plastic >= 3.6 MeV: P(wall|E) in three bins, wall tail, crossed cells (arm sums); non-negative two- and three-place mixtures -> mix.csv"""
from gana import one,AR
import numpy as np,pandas as pd,itertools,os
from scipy.optimize import minimize
D='/media/ucla/work/ntof_pass2/holistic/early/'; EB=np.array([3.6,4.4,5.2,6.4]); WM=np.array([.32,.30,.34,.33]); W16=np.array([.76,.78,.72,.77]); sw=float(os.environ.get("SW",1)); WM=WM/sw; W16=W16/sw; T={}   # DBAC
for t in('cap','near','up','down','board','front','plate','wrap'):
    d,n=one('h77_'+t); d=d[d.arm>=0]; a=d.arm.to_numpy(int); G=d[['g0','g1','g2','g3']].to_numpy(); gm=G.max(1); g=G.argmax(1); P=d[['p0','p1']].to_numpy(); pm=P.max(1); b=P.argmax(1); S=sum(np.histogram(P[:,i],EB)[0] for i in(0,1)); N=sum(np.histogram(P[gm>WM[a],i],EB)[0] for i in(0,1)); q=(gm>WM[a])&(pm>3.6)
    c0=((g==0)&(b==1))|((g==3)&(b==0)); c1=((g==0)&(b==0))|((g==3)&(b==1)); T[t]=np.r_[S,N,q.sum(),(q&(gm>W16[a])).sum(),(q&c0).sum(),(q&c1).sum()]/1.5e6
print(pd.DataFrame({t:np.r_[x[3:6]/x[:3],x[7]/x[6],x[8]/x[6],x[9]/x[6]] for t,x in T.items()},index=['P0','P1','P2','wtail','cross','cross, other convention']).round(3).to_string())
obs=lambda x:np.r_[x[3:6]/x[:3],x[7]/x[6],x[8]/x[6]]
Y=pd.read_csv(D+'pcoin_fig.csv',index_col=0); U=pd.read_csv(D+'topo_sub.csv'); O=[]
for c in('3He','B4C'):
    u=U[U.cfg==c]; y=np.r_[Y.loc['data '+c,['P0','P1','P2']].to_numpy(float),u.wtail.mean(),u.cross.mean()]; s=np.r_[y[:3]*.08,.03,.004]; print(c,'data',y.round(3))
    for k in(1,2,3):
        best=[]
        for co in itertools.combinations(T,k):
            f=lambda p:(((obs(sum(np.exp(v)*T[t] for v,t in zip(np.r_[0,p],co)))-y)/s)**2).sum()
            r=min((minimize(f,np.full(k-1,x0),method='Nelder-Mead') for x0 in(-2,0,2)),key=lambda r:r.fun) if k>1 else None; p=np.r_[0,r.x] if k>1 else np.zeros(1); w=np.exp(p); h=np.array([T[t][:3].sum() for t in co])*w; best.append((r.fun if k>1 else f(np.zeros(0)),co,(h/h.sum()).round(2),(w/w.sum()).round(2)))
        for q in sorted(best,key=lambda q:q[0])[:8 if k<3 else 3]: print(k,round(q[0],1),q[1],'share of hard singles',q[2],'of gammas',q[3]); O.append(dict(cfg=c,k=k,chi2=q[0],src=' + '.join(q[1]),share=' '.join(map(str,q[2]))))
pd.DataFrame(O).to_csv(D+'mix.csv',index=False)
