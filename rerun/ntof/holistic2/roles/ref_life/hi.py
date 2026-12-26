"""hi.py -- the events above the capture lines: lifetime per energy slice, arm and start time, 12B + constant only (cosmics at beam gain +-2 %, 8Li proportional to the 12B with 11.3 Hz per 71 per pulse in 3.3-7.5) """
from base import *; from et import OG; from scipy.optimize import least_squares
from scipy.stats import chi2 as c2
def f(E,t,bars=range(8),ec=.02,runs=None,cls=(0,1),pr=True,lab='',leak=False):
    d=data(E=E,t=t,bars=bars,runs=runs,cls=cls); T=d['T']; cos=OG[list(bars)][:,es(*E)].sum()/TOFF*d['nb']*1e-3; dt=np.diff(T); r8=.95*11.3/(71.2/29.3)     # Hz of 8Li per (12B per ms per nominal pulse)
    n=d['n']; e29=expo(T,29.)
    def mu(p): return p[0]*1e3*expo(T,p[1])+p[0]*1e3*r8*1e-3*1.045*dt+cos*dt*p[2]+(p[3]*1e3*powr(T,4.1,20.) if leak else 0)
    N0=max((n-cos*dt).sum()/e29.sum(),1)/1e3
    def res(p): p=np.r_[p,0] if len(p)==3 else p; m=np.maximum(mu(p*np.array([N0,29,1,N0])),1e-3); return np.r_[np.sign(n-m)*np.sqrt(np.maximum(2*(m-n+np.where(n>0,n*np.log(np.maximum(n,1)/m),0)),0)),(p[2]-1)/ec]
    o=least_squares(res,[1.,1.,1.]+([.1] if leak else []),x_scale=.01); C=np.linalg.inv(o.jac.T@o.jac); x=o.x
    if pr: print(f'{lab} E {E} t {t}: tau {x[1]*29:.2f}+-{C[1,1]**.5*29:.2f} cos {x[2]:.3f} {("leak %.3f+-%.3f"%(x[3],C[3,3]**.5)) if leak else ""} chi2 {2*o.cost:.0f}/{len(n)-len(x)+1} N {n.sum():.0f} cosmics {cos*dt.sum():.0f}',flush=True)
    return x[1]*29,C[1,1]**.5*29,2*o.cost,len(n)-2,o,T,n,mu(np.r_[x,0][:4]*np.array([N0,29,1,N0]))
if __name__=='__main__':
    for E in((7.7,8.5),(8.5,9.5),(9.5,10.5),(10.5,13),(8.5,13),(9.5,13),(13,20)):
        if E==(13,20): 
            d=data(E=E,t=(12,79)); c=OG[:,es(*E)].sum()/TOFF*d['nb']*1e-3; print('13-20 MeV / cosmics by time',[(round(d['n'][a:b].sum()/(c*(b-a)),3),round(d['n'][a:b].sum()**.5/(c*(b-a)),3)) for a,b in((0,4),(4,8),(8,13),(13,28),(28,48),(48,67))]); continue
        for t0 in(12,16,20,25,30): f(E,(t0,79))
        f(E,(12,79),leak=True); f(E,(20,79),leak=True)
    for i in range(8): f((8.5,13),(20,79),bars=(i,),lab='bar '+'ABCD'[i//2]+str(i%2+1))
    for i in range(8): f((8.5,13),(30,79),bars=(i,),lab='bar '+'ABCD'[i//2]+str(i%2+1))
    for i in range(8):
        d=data(E=(13,20),t=(12,79),bars=(i,)); c=OG[[i]][:,es(13,20)].sum()/TOFF*d['nb']*1e-3; print('bar','ABCD'[i//2]+str(i%2+1),'13-20 / cosmics',[(round(d['n'][a:b].sum()/(c*(b-a)),2),round(d['n'][a:b].sum()**.5/(c*(b-a)),2)) for a,b in((0,4),(4,8),(8,18),(18,38),(38,67))])
