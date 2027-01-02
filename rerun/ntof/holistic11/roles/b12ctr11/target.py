"""target.py [gain factor on the non-production sets] -- 12B part of plastic pulses with / without an own-wall pulse for no target, B4C, 3He of 14-16 July (control), relative to production.
y(t)/Q = x z(t) + R c(t) (t/10)^d ; z = 12B of production from 42-79 ms (cosmics removed), c = production minus z. d = 0 or free. Six bars with good gain; each bar alone. -> target[_g].csv"""
from lib11 import *; import sys; from scipy.optimize import least_squares
G=float(sys.argv[1]) if len(sys.argv)>1 else 1.; GOOD=[0,1,3,4,5,6]; C,Lc=cosm(); P,QP,nP,_=load(SETS['prod']); O=[]; print('QP',QP,nP)
LS=P[(P.t>42)&(P.t<79)]; H=lambda d,e:np.histogram(d.t,e)[0].astype(float)
def sel(d,lo,hi,w,bars,g=1.): E=d.E*g; m=(E>lo)&(E<hi)&d.bar.isin(bars); return d[m&((d.gE>WT)==bool(w))] if w in(0,1) else d[m]
for s in('none','B4C','pre'):
    if not all(os.path.exists(f'run/q_{r}.json') for r in SETS[s]): continue
    D,Q,nb,_=load(SETS[s]); print(s,Q,nb)
    for lo,hi in BANDS+[(9,13),(3,9)]:
        for w in(0,1,2):
            for bars,bn in [(GOOD,'six')]+([([b],BARS[b]) for b in range(8)]):
                c=sel(C,lo,hi,w,bars); cz=len(c)/Lc; L=len(sel(LS,lo,hi,w,bars)); B=(L-cz*nP*.037)/QP/ex(42,79); eB=L**.5/QP/ex(42,79)
                if B<=0: continue
                for t0 in((4,7,10) if bn=='six' else (7,)):
                    e=np.linspace(t0,19.9,1+int((19.9-t0)/1.5)); h=H(sel(P,lo,hi,w,bars),e); z=B*ex(e[:-1],e[1:]); cc=h/QP-cz*np.diff(e)*1e-3*nP/QP-z; y=H(sel(D,lo,hi,w,bars,G),e); yc=cz*np.diff(e)*1e-3*nb/Q; tm=.5*(e[1:]+e[:-1])
                    for free in(0,1):
                        mod=lambda p:p[0]*z+p[1]*cc*(tm/10)**(p[2] if free else 0)+yc
                        def res(p): m=mod(p); return (y/Q-m)/np.sqrt(np.maximum(m,1/Q)/Q+(p[1]**2)*h/QP**2)
                        f=least_squares(res,[.5,.2,0.][:2+free]); cov=np.linalg.pinv(f.jac.T@f.jac); O.append(dict(set=s,band=f'{lo}-{hi}',cls=('no wall','wall','all')[w],bars=bn,t0=t0,free=free,x=f.x[0],e=np.hypot(cov[0,0]**.5,f.x[0]*eB/B),R=f.x[1],d=f.x[2] if free else 0,chi2=2*f.cost,ndf=len(y)-2-free,B=B,eB=eB,n=y.sum(),capt_share=1-z.sum()/(z+cc).sum()))
O=pd.DataFrame(O); O.to_csv('target.csv' if G==1 else f'target_{G:g}.csv',index=False); pd.set_option('display.width',200); print(O[O.bars=='six'].round(3).to_string())
