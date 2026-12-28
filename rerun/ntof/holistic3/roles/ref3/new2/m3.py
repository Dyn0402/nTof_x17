"""Joint fit of both photos: poses, f, one height and in-plane shift per chamber bar, principal points; object sphere centre and diameter."""
from marex10 import *
def J(sh=10.,sf=.04,spp=25.,drop=(),rng=None):
    N=[(n,k) for n in Q for k in Q[n] if (n,k) not in drop]; X=np.array([(P3[k][0],220,P3[k][1]) for n,k in N],float); U=np.array([Q[n][k] for n,k in N],float)+(0 if rng is None else rng.normal(0,3,(len(N),2))); ci=np.array(['ABCD'.index(k[0]) for n,k in N]); pi=np.array(['225','228'].index(n) for n,k in N) if 0 else np.array([0 if n=='225' else 1 for n,k in N])
    def fun(x):
        c=x[:12].reshape(2,6); f=x[12]*1000; pp=x[13:17].reshape(2,2)*100; h=x[17:29].reshape(4,3)*10; o=x[29:32]; D=x[32]; r=[]
        for i in (0,1):
            m=pi==i; r.append(((pr(c[i],f,(X+h[ci]*[1,1,1])[m])+pp[i]-U[m])/4).ravel()); q=pr(c[i],f,o)[0]+pp[i]; n=('225','228')[i]; r.append((q-O[n][:2])/3); r.append([(D*f/np.linalg.norm(o-c[i][3:])-O[n][2])/1.5])
        return np.concatenate(r+[[(f-1864)/(1864*sf)],pp.ravel()/spp,(h*[1/4,1/sh,1/4]).ravel()])
    b0=go(1900)[0]; x0=np.r_[b0['225'],b0['228'],1.9,[0]*4,[0]*12,0,0,0,40]; s=least_squares(fun,x0,loss='soft_l1',x_scale=np.r_[([.05]*3+[20]*3)*2,.03,[.2]*4,[1]*12,10,10,10,2]); return s
for l,k in dict(base={},flat=dict(sh=1),tall=dict(sh=20),ffree=dict(sf=.05),pp60=dict(spp=60),pp5=dict(spp=5)).items():
    s=J(**k); print(l,'cost',round(s.cost,1),'f',round(s.x[12]*1000),'pp',(s.x[13:17]*100).round(),'heights',(s.x[17:29].reshape(4,3)[:,1]*10).round(),'centre',s.x[29:32].round(),'D %.1f'%s.x[32])
r=np.random.default_rng(1); S=np.array([J(rng=r).x[29:33] for _ in range(20)]); print(S.mean(0).round(1),S.std(0).round(1))
