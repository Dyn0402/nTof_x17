"""s5.py -- closure of the tube law on two runs that were not in the fit, same target: 224457 (split, 1325 V class) and 224570 (fan-out, production). The light at each rate comes from the scans, the bend from scanpar.csv; only one gain per bar and run is free (and a rate factor w, tested). -> closure_runs.csv"""
import warnings; warnings.filterwarnings('ignore'); from s4 import *; from scipy.optimize import minimize_scalar
H3='/media/ucla/work/ntof_pass2/holistic3/ref3/room2/'; S=pd.read_csv('scanpar.csv').set_index('bar'); RR=pd.read_csv('scanres.csv')
STEP={}   # a loss behind the tube on 20 July (path 'P' = fan-out from 224516 on) was tried and refuted (pathloss.py, slices.py, muon2.py); kept empty
def Rp(b,path): return 1. if path=='T' else S.R[b]*(STEP.get(b,1.) if path=='P' else 1.)
def law(x,b,V,path): r=S.loc[b]; R=Rp(b,path); return R*fS(x/R,r.s*(V/1400)**r.beta,r.p,r.q)
V57=dict(A1=1325,A2=1275,B1=1325,B2=1300,C1=1300,C2=1300,D1=1300,D2=1300)
def ranks(r,b,Kq,t0=2.,t1=11.):
    z=np.load(H3+f'r_{r}.npz'); i,j=np.searchsorted(z['TE'],[t0-.01,t1-.01]); q=float(z['Q_'+b[0]]); h=z['H_'+b][i:j].sum(0); AE=z['AE']; f=lambda k:mv_at(h,AE,k*q); return f(Kq),np.hypot((f(Kq*.9)-f(Kq*1.1))/.2/np.sqrt(Kq*q),.006*f(Kq)),(z['TE'][i],z['TE'][j])
if __name__=='__main__':
    O=[]
    for b in BARS:
        d=RR[(RR.bar==b)&(RR.run==224466)&(RR.step=='1200')]; d2=RR[(RR.bar==b)&(RR.run==224466)&(RR.step=='1600')].set_index('j').x; L=d2/ (d2.reindex(d.j)/d.set_index('j').x).mean()      # light in units of the linear mV at 1200 V, split
        for r,V,path in((224457,V57,'T'),(224570,VP,'P')):
            for w in(.9,1.,1.1):
                j=L.index.to_numpy(); m,e,t=ranks(r,b,K[j]*w); k=m>LO; g=lambda lg,lin=False:(np.exp(lg)*L.to_numpy()[k] if lin else law(np.exp(lg)*L.to_numpy()[k],b,V[b],path)); c=lambda lg,lin=False:(((m[k]-g(lg,lin))/e[k])**2).sum(); q=min((minimize_scalar(c,bounds=(a,a+1.2),method='bounded') for a in(-.5,.5,1.5)),key=lambda q:q.fun); ql=min((minimize_scalar(lambda lg:c(lg,True),bounds=(a,a+1.2),method='bounded') for a in(-.5,.5,1.5)),key=lambda q:q.fun)
                O.append(dict(bar=b,run=r,w=w,gain=np.exp(q.x),chi2=q.fun,ndf=k.sum()-1,chi2_linear=ql.fun,m_last=m[-1],pull=' '.join(f'{x:+.3f}' for x in (m[k]/g(q.x)-1))))
    O=pd.DataFrame(O); O.to_csv('closure_runs.csv',index=False); pd.set_option('display.width',250); print(t); print(O.round(2).to_string(index=False))
