"""height.py SRC -- height of the bromine by my own fit: smooth background + 6 resonances with free areas, common H (and t0 free or fixed); also model-free peak maxima."""
from scan import *
from scipy.optimize import least_squares
RES=[('35_79_Bromine',79,35.8,1.06),('35_79_Bromine',79,53.7,1.05),('35_81_Bromine',81,101.2,1.05),('35_81_Bromine',81,135.6,1.05),('35_79_Bromine',79,238.9,1.04),('35_79_Bromine',79,318.6,1.04)]
from toa import _x
def tem(i,H,t0,T,dl=0.):
    n,A,E0,w=RES[i]; key=(n,i)
    if key not in _x:
        sig(n,19.6,0,np.array([100.]),A); g,o=_x[n]; q=(g>E0/w)&(g<E0*w); _x[key]=(g,np.where(q,o,0))
    old=_x[n]; _x[n]=_x[key]; s=sig(n,H+dl,t0,T,A); _x[n]=old; return s/max(s.max(),1e-30)
WIN=[(203,265),(172,206),(131,151),(113,131),(84,98.5),(74.5,84)]
def fitone(Y,TE,i,t0,n=4,nk=4):
    v,T=reb(Y,TE,*WIN[i],n); B=design(T,nk); f=lambda h:chi(v,T,B,tem(i,h,t0,T))[0]
    hs=np.arange(19.3,20.0,.02); c=np.array([f(h) for h in hs]); j=c.argmin(); hs=hs[max(j-1,0)]+np.arange(0,.041,.004); c=np.array([f(h) for h in hs]); j=int(np.clip(c.argmin(),1,len(c)-2)); p=np.polyfit(hs[max(0,j-3):j+4],c[max(0,j-3):j+4],2); h=-p[1]/2/p[0]; nd=len(v)-nk-4; return h,1/np.sqrt(p[0])*max(1,(c.min()/nd)**.5),c.min(),nd
if __name__=='__main__':
    Y,TE=data(sys.argv[1])
    for t0 in (0.,):
        R=[fitone(Y,TE,i,t0) for i in range(6)]; [print(f'Br {RES[i][2]:6.1f} eV  H {r[0]:.3f} +- {r[1]:.3f}  chi2 {r[2]:.0f}/{r[3]}') for i,r in enumerate(R)]
        h,e=np.array([r[0] for r in R]),np.array([np.hypot(r[1],.01) for r in R]); v=np.array([vel(q[2]) for q in RES]); w=1/e
        m=(h*w**2).sum()/(w**2).sum(); p,C=np.polyfit(v,h,1,w=w,cov='unscaled'); print(f'common H {m:.3f} +- {1/np.sqrt((w**2).sum()):.3f} rms {np.std(h):.3f};  t0 free: H {p[1]:.3f} +- {C[1,1]**.5:.3f}, t0 {-p[0]*1000:.0f} +- {C[0,0]**.5*1000:.0f} ns')
