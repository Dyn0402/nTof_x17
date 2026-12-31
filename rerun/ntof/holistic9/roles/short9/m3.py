"""m3.py -- limit on the early hard pulses (3-7 MeV, 1-20 ms, 3He) from aluminium with the full 28Al information (spectra and height), and the captures near the detectors"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('m2.py').read())
from scipy.optimize import minimize
C=pd.read_csv('../../holistic5/chain/cap1_vol.csv'); C=C[(C.Z==13)]; out={}
Hd=lambda t,ns:C[(C.target==t)&C.name.isin(ns)].hard.sum(); M_=A[s]/e[s,None]; Y=y[s]/e[s]; x0,r0=nnls(M_,Y); c0=r0**2; S2=max(1.,c0/(len(s)-len(K))); print('best chi2 %.1f for %d, errors scaled by %.2f'%(c0,len(s)-len(K),S2**.5))
for t in('3He','B4C','none'):
    ns=sum([v for v in G4.values() if v],[]); h=np.array([Hd(t,G4[k]) if G4[k] else C[(C.target==t)&~C.name.isin(ns)].hard.sum() for k in K]); tot=h.sum(); Rr=[]
    for eff in(True,False):
        def f(x): return S2*2.71-(((M_@(x[:-1]*x[-1])-Y)**2).sum()-c0)-S2*((x[-1]-1)/(.15 if eff else 1e-3))**2
        best=0
        for k in range(8):
            r=minimize(lambda x:-(x[:-1]@h)/50,np.r_[x0*np.random.default_rng(k).uniform(.6,1.4,len(K))+.05,1.],bounds=[(0,12)]*len(K)+[(.5,1.5)],constraints=[dict(type='ineq',fun=f)],method='SLSQP',options=dict(maxiter=500))
            if f(r.x)>-1e-2 and -r.fun*50>best: best=-r.fun*50; X=r.x
        Rr.append(best)
    P={sg:nnls(np.r_[M_,np.eye(len(K))/sg],np.r_[Y,np.ones(len(K))/sg])[0] for sg in(.3,.6,1.5)}
    print(t,'Al hard in Geant4 %.0f'%tot,'| with the place mixture',{sg:round(v@h) for sg,v in P.items()},'| 95 %% limit %.0f (%.2f x), without the efficiency error %.0f (%.2f x)'%(Rr[0],Rr[0]/tot,Rr[1],Rr[1]/tot),'at',dict(zip(K,X[:-1].round(1))) if t=='3He' else '')
nr=n0.copy(); print('decays near the detectors, Geant4 %.0f'%nr[:-1].sum() if K[-1]=='al_far' else K,{sg:round(sum(a*b for k,a,b in zip(K,v,nr) if k!='al_far')) for sg,v in P.items()})
