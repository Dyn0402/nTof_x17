"""level.py -- (1) intercept of the low pairs on the main triggers inside beam windows: L = K + rho*(M-K_M) + c*(t/30)^-n. No life used. K in Hz per window, total (incl. 8Li)."""
from com import *; from scipy.optimize import least_squares
def icpt(lo,hi=79,n=None,npri=(4.5,1.),sel=None,a8=9.8,bars=None,cap=True):
    nw=len(W) if sel is None else sel.sum(); xb=((W.x8+W.q*np.exp(-.045/tau8)) if sel is None else (W.x8+W.q*np.exp(-.045/tau8))[sel]).mean(); cb=COS.sum() if bars is None else COS[bars].sum(); f=1 if bars is None else len(bars)/8
    l,la=hist(sel,0,bars,lo,hi); m,ma=hist(sel,1,bars,lo,hi); t=np.arange(lo,hi)+.5; KM=(cb+a8*f*xb)*nw*1e-3; y=l-la; x=m-ma-KM
    def f_(p):
        r=y-p[0]*nw*1e-3-p[1]*x-(p[2]*nw*1e-3*(t/30)**-p[3] if cap else 0); return np.r_[r/np.sqrt(l+la+p[1]**2*(m+ma)),(p[3]-npri[0])/npri[1] if n is None else (p[3]-n)*1e4,0 if cap else p[2]]
    o=least_squares(f_,[8.,.27,20.,n or npri[0]],x_scale=[1,.01,1,.1]); C=np.linalg.inv(o.jac.T@o.jac); return o.x,np.sqrt(np.diag(C)),(o.fun[:len(y)]**2).sum(),len(y)-(3 if cap else 2)-(n is None),xb
if __name__=='__main__':
    s=lambda l,o:print(f"{l:28s} K {o[0][0]:.2f}+-{o[1][0]:.2f} rho {o[0][1]:.4f} c {o[0][2]:.1f} n {o[0][3]:.2f}+-{o[1][3]:.2f} chi2 {o[2]:.0f}/{o[3]}  x8 {o[4]:.3f}")
    print('expected total: life9 5.3+3.0=%.2f ; old 3.5+3.0'%(5.3+.309*9.8*1.02)); 
    for lo in(45,50,55): s(f'no capture term from {lo}',icpt(lo,cap=False))
    for lo in(20,25,30,35,40): s(f'n free from {lo}',icpt(lo,npri=(4.5,3.)))
    for n in(3.5,4.5,5.5,6.5): s(f'n {n} from 30',icpt(30,n=n))
