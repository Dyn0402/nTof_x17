import sys,itertools; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/stage3')
import spline_map as SM, numpy as np, pandas as pd
M=SM.load('/media/ucla/work/ntof_pass2/d239/map/angle_map.json')
F='/media/ucla/work/ntof_pass2/gaps/team/foil/'
def phi(m,x,y): b=m['tilt_basis']; return SM.tensor_eval(m['tilt']['phi'],x,y,b['lo'],b['hi'],b['h'])
def cellphi(m,u,v):
    o=np.linspace(-22.5,22.5,10); return np.array([phi(m,(a+o)[:,None].repeat(10,1).ravel(),(b+o)[None].repeat(10,0).ravel()).mean() for a,b in zip(u,v)])
def reg(P,L,u,v,w):
    ok=np.isfinite(P+L); A=np.c_[L,np.ones_like(u),u/100,v/100][ok]; W=np.sqrt(w[ok]); c,*_=np.linalg.lstsq(A*W[:,None],P[ok]*W,rcond=None)
    pr=A[:,1:]; f=lambda y:y-pr@np.linalg.lstsq(pr*W[:,None],y*W,rcond=None)[0]; a,b=f(P[ok]),f(L[ok]); r=(W**2*a*b).sum()/np.sqrt((W**2*a*a).sum()*(W**2*b*b).sum())
    return c[0],r,ok.sum(),a.std(),b.std()
for lim in (175,125):
  for arm in 'ACD':
    R=pd.read_csv(F+f'map1_{arm}.csv')
    for p in 'xy':
        q=R[(R.view==p)&(R.Te<25)&(R['T']>500)&(R['T']<1250)&(abs(R.u)<=lim)&(abs(R.v)<=lim)]
        if arm=='D': q=q[(q.u<130)&~((q.u<-120)&(q.v<75)) & ~((q.u>0)&(q.u<50)&(p=='x'))]
        m=M['maps'][arm]; G=np.full((8,8),np.nan); W=np.zeros((8,8)); i=((q.u+175)/50).round().astype(int); j=((q.v+175)/50).round().astype(int)
        G[i,j]=np.log(q['T']*q.vrel); W[i,j]=1/(np.maximum(q.Te/q['T'],.01)**2+.02**2)
        c=np.arange(8)*50-175.; U,V=np.meshgrid(c,c,indexing='ij'); u,v=U.ravel(),V.ravel(); P=cellphi(m,u,v)
        s=reg(P,G.ravel(),u,v,W.ravel()); null=[]
        for f in range(8):
            g,w=(np.rot90(X,f%4) if f<4 else np.rot90(X,f%4).T for X in (G,W))
            for a,b in itertools.product(range(0,8,2),repeat=2):
                if f==0 and a==b==0: continue
                gg,ww=(np.roll(X,(a,b),(0,1)) for X in (g,w)); null.append(reg(P,gg.ravel(),u,v,ww.ravel())[:2])
        n=np.array(null); print(f'|xy|<={lim} {arm}{p} slope {s[0]:6.1f} mm  r {s[1]:+.2f}  cells {s[2]}  rms phi {s[3]:.2f} mm lnT {s[4]:.3f} | null slope sd {n[:,0].std():.1f} r sd {n[:,1].std():.2f} p {np.mean(abs(n[:,1])>=abs(s[1])):.3f}')
