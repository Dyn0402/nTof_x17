"""bars.py -- mean life per bar in energy ranges; constant fixed (beam-off cosmics + 8Li), constant free. Pure exponential above 8 MeV from 20 ms, below with the capture subtraction of h4b restricted to... (only ratio to the other bars used)."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/ref4c'); import h4b,numpy as np; B=h4b.B
from scipy.optimize import least_squares
N=['A1','A2','B1','B2','C1','C2','D1','D2']
def fit(bars,E,t=(20,79),free=False,a8=10.,cs=None,h=None,back=False,pw=False):
    D=B.data(E=E,t=t,bars=bars,cosscale=cs); T=D['T']; n=D['n']-D['acc']; n=n if h is None else h; vn=np.maximum(D['n'],1); f8=h4b.fr(E)*len(bars)/8; K=D['cos']*np.ones(len(n))+a8*D['x8']*f8; S=n.sum()/B.expo(T,29).sum()
    f=lambda p:(n-p[0]*S*B.expo(T,p[1])-K*(p[2] if free else 1))/np.sqrt(vn)
    o=least_squares(f,[1,29.,1.][:3 if free else 2]); C=np.linalg.inv(o.jac.T@o.jac); r=(o.fun**2).sum(); return o.x[1],C[1,1]**.5,(o.x[2] if free else 1),(C[2,2]**.5 if free else 0),r,len(n)-len(o.x),K.mean()/D['nb']*1e3,D
if __name__=='__main__':
    for E in((7.5,9.5),(8.,13.),(9.,13.),(10.,13.),(13.,20.)):
        print('E',E)
        for i in range(8):
            a=fit([i],E); b=fit([i],E,free=True); c=fit([i],E,t=(28,79),free=True); D=a[7]; print(f"  {N[i]} fix {a[0]:6.2f}+-{a[1]:.2f} chi2 {a[4]:.0f}/{a[5]} | free {b[0]:6.2f}+-{b[1]:.2f} const x {b[2]:.2f}+-{b[3]:.2f} chi2 {b[4]:.0f} | >28 ms {c[0]:6.2f}+-{c[1]:.2f} | n {D['n'].sum():.0f} cosm Hz {D['cos']/D['nb']*1e3:.3f}")
        for l,b_ in(('all',range(8)),('no C1',[0,1,2,3,5,6,7])): a=fit(list(b_),E); b=fit(list(b_),E,free=True); print(f"  {l:5s} fix {a[0]:.2f}+-{a[1]:.2f} chi2 {a[4]:.0f} free {b[0]:.2f}+-{b[1]:.2f} x {b[2]:.2f}+-{b[3]:.2f} chi2 {b[4]:.0f}")
