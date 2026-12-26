"""fin1.py -- 1D fit with the capture time shape measured by the energy-time fit; muons; DREAM tracks with constant and tail free"""
from t2 import *; from et import *; from scipy.optimize import least_squares, minimize
SM=(.3,12.,.05)
if __name__=='__main__':
    for lab,ed in(('2.5',ED),('3.3',ED[2:])):
        b=fitET(prep(ed,(20,79)),smooth=SM); g=b['g']; d=data(); T=d['T']; cos=OG[:,es(3.3,7.5)].sum()/TOFF*d['nb']*1e-3; n=d['n']; dt=np.diff(T)
        def mu(p): return p[0]*1e5*expo(T,p[1])+p[2]*1e5*g/g.sum()+(cos*p[4]+p[3]*d['x8'])*dt+d['acc']
        def res(p): m=np.maximum(mu(p),1); return np.r_[np.sign(n-m)*np.sqrt(2*(m-n+n*np.log(n/m)).clip(0)),(p[3]-11.3)/1.6,(p[4]-1)/.01]
        o=least_squares(res,[3.,29,3.,11.3,1.],x_scale=[1,1,1,1,.01]); C=np.linalg.inv(o.jac.T@o.jac); print(f'1D, tail shape from E x t ({lab}): tau {o.x[1]:.3f}+-{C[1,1]**.5:.3f} chi2 {2*o.cost:.0f}/{len(n)-3}')
    P=np.load('../lifetime/mu2.npz')['P']; same=(P[:,1]==P[:,2])
    for a1,a2,lo,hi in((100,150,.6,45),(60,100,.6,45),(150,150,.6,45),(80,120,.8,30),(100,100,.6,20),(120,200,.5,45)):
        x=P[same&(P[:,4]>=a1)&(P[:,5]>=a2),3]/1e3; x=x[(x>lo)&(x<hi)]; f=lambda p:1e9 if not(.3<p[0]<8 and 0<p[1]<1) else -np.log(p[1]*np.exp(-(x-lo)/p[0])/p[0]/(1-np.exp(-(hi-lo)/p[0]))+(1-p[1])/(hi-lo)).sum()
        o=minimize(f,[2,.6],method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-6)); ts_=np.linspace(o.x[0]*.75,o.x[0]*1.35,61); v=np.array([min(f([t_,s]) for s in np.linspace(max(.02,o.x[1]-.15),min(.98,o.x[1]+.15),41)) for t_ in ts_]); k=ts_[v<o.fun+.5]; print(f'muon {a1},{a2} mV {lo}-{hi} us: tau {o.x[0]:.3f} ({k[0]:.2f}-{k[-1]:.2f}) n {len(x)}')
    d=pd.read_parquet('../lifetime/dream_tracks.parquet'); d=d[(d.dca_source_mm.abs()<40)&(d.low_charge!=True)].drop_duplicates(['run','subrun','tag','event_id','arm']); L=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/trigger/livetime_sub.csv'); L['rn']=L.run.str[4:].astype(int); L=L[(L.rn>=84)&(L.lo>=14)]; G=L.groupby(['lo','hi'])[['ms_total','live_ms','k_live','k_all']].sum().reset_index(); f_=(G.k_all/(G.k_live/G.live_ms*G.ms_total)).to_numpy(); ef=1/G.k_live.to_numpy()**.5; TT=np.r_[G.lo,G.hi.iloc[-1]]
    for lab,s in(('A+C',d.arm!=''),('A',d.arm=='A'),('C',d.arm=='C')):
        for t0 in(20,25):
            for tl in(False,True):
                k=TT[:-1]>=t0; Tk=np.r_[TT[:-1][k],TT[-1]]; h=np.histogram(d.t[s],TT)[0][k].astype(float); ff=f_[k]; e=np.sqrt(h+(h*ef[k])**2); N=h.sum()/20
                def m(p): return (p[0]*N*expo(Tk,p[1])/6+p[2]*N/50*np.diff(Tk)+(p[3]*N/10*powr(Tk,4.1,20.) if tl else 0))*ff
                r=lambda p:np.r_[(m(p)-h)/e,(p[2]*0)]; x0=[1,29,.3]+([.1] if tl else []); o=least_squares(r,x0,x_scale=[1,1,1]+([1] if tl else [])); C=np.linalg.inv(o.jac.T@o.jac); c=o.x[2]*N/50*(Tk[-1]-Tk[0])*ff.mean()/h.sum(); print(f'DREAM {lab} from {t0} tail {tl}: tau {o.x[1]:.2f}+-{C[1,1]**.5:.2f} const {100*c:.1f}+-{100*C[2,2]**.5*N/50*(Tk[-1]-Tk[0])*ff.mean()/h.sum():.1f} % tail {o.x[3] if tl else 0:.3f} chi2 {2*o.cost:.1f}/{len(h)-len(x0)}')
