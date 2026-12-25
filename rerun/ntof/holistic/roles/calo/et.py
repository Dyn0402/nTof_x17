"""Energy-time plane, emulated triggers of 34 sub-runs (trg3, runs >= 224582, 160 bunches each) + trg2 production runs; no DREAM.
(1) time profile of triggers above 8.3 MeV (no capture can be there) -> lifetime from energy-selected events; (2) template fit per arm: N(E,t) = B(E) exp(-t/tau) + C(E) c(t) + cosmics(E) dt with B, C free spectra, c free in every bin."""
from q2a import *
from scipy.optimize import least_squares,minimize
def load3(sel=None):
    O=[];BB=[]
    for F in sorted(glob.glob('trg3/*_224???.parquet')):
        r=int(F[-14:-8]); 
        if r<224582 or (sel is not None and not sel(r)): continue
        d=pd.read_parquet(F); b=pd.read_parquet(F.replace('.parquet','_b.parquet')); d=cal(d[d.ctl==0].copy()); O.append(d[d.hw&(d.P>=3.3)&(d.Wm>=.32)]); BB.append(b)
    return pd.concat(O,ignore_index=True),pd.concat(BB,ignore_index=True)
if __name__=='__main__':
    D,B=load3(); D2,B2=load(); D=pd.concat([D,D2]); NB=len(B)+len(B2); NP=(B.q.sum()+B2.q.sum())/7e12; c,Tc=cosm(); print('bunches',NB,'nominal pulses',round(NP),'cosmic windows',Tc/80)
    ED=np.array([1.5,3,5,8,12,16,20,25,30,36,43,52,64,79.])
    for nm,arms in(('A+B (linear)',(0,1)),('C+D',(2,3)),('all',(0,1,2,3))):
        for lo,hi in((8.3,12),(9,12),(12.5,16),(13.4,30)):
            x=D[D.arm.isin(arms)&(D.P>=lo)&(D.P<hi)]; k=(c.arm.isin(arms)&(c.P>=lo)&(c.P<hi)).sum()/Tc*np.diff(ED)*NB; h=np.histogram(x.t,ED)[0]
            def res(p): m=p[0]*p[1]*(np.exp(-ED[:-1]/p[1])-np.exp(-ED[1:]/p[1]))+k*p[2]; return np.r_[(h-m)/np.sqrt(np.maximum(m,1)),(p[2]-1)/.05]
            s=3; f_=lambda p:np.r_[res(p)[2:]]; o=least_squares(f_,[max((h-k).sum()/30,1),29.,1.]); cv=np.linalg.inv(o.jac.T@o.jac); print(f'{nm} {lo}-{hi} MeV n {h.sum()} cos {k.sum():.0f}: per pulse {(h.sum()-k.sum())/NP:.4f}+-{h.sum()**.5/NP:.4f}  tau {o.x[1]:.1f}+-{cv[1,1]**.5:.1f} (from 5 ms) chi2 {2*o.cost:.1f}/{len(h)-2-2}  cos norm {o.x[2]:.2f}'); 
            print('    data-cos per ms per 1e3 pulses',((h-k)/np.diff(ED)/NP*1e3).round(2),'+-',(np.sqrt(h)/np.diff(ED)/NP*1e3).round(2))
    e=np.r_[np.arange(3.3,7.1,.4),7.3,7.7,8.2,9,10,11,13.4,16]; T=np.array([1.5,2,3,4,5,6,7,8,9,10,12,14,16,18,20,22.5,25,30,36,43,52,64,79]); out=[]; np_=dict()
    for a in range(4):
        x=D[D.arm==a]; H=np.histogram2d(x.P,x.t,[e,T])[0]; kc=np.histogram(c.P[c.arm==a],e)[0]/Tc*NB; K_=np.outer(kc,np.diff(T)); nE,nT=H.shape
        def run(tau,H=H):
            b=tau*(np.exp(-T[:-1]/tau)-np.exp(-T[1:]/tau)); ct=np.maximum(H.sum(0)-b*H[:,-3:].sum()/b[-3:].sum(),1e-3); Bs=np.maximum((H-K_)[:,-3:].sum(1)/b[-3:].sum(),1e-3); Cs=np.maximum(H[:,3:8].sum(1)-Bs*b[3:8].sum(),1e-6); Cs/=Cs.sum()
            for _ in range(3000):
                M=np.outer(Bs,b)+np.outer(Cs,ct)+K_; r=H/M; Bs*=(r@b)/b.sum(); M=np.outer(Bs,b)+np.outer(Cs,ct)+K_; r=H/M; ct*=(Cs@r); M=np.outer(Bs,b)+np.outer(Cs,ct)+K_; r=H/M; Cs*=(r@ct)/ct.sum(); Cs/=Cs.sum()
            M=np.outer(Bs,b)+np.outer(Cs,ct)+K_; return Bs,Cs,ct,M,2*np.sum(M-H+np.where(H>0,H*np.log(np.maximum(H,1e-9)/M),0))
        L=[(t,run(t)[-1]) for t in(27,28,29.14,30,31)]; pf=np.polyfit(*zip(*L),2); tb=-pf[1]/2/pf[0]; Bs,Cs,ct,M,dev=run(29.14); n12=Bs.sum()*29.14; rng=np.random.default_rng(1); bs=[run(29.14,rng.poisson(M)) for _ in range(8)]
        en=np.std([z[0].sum()*29.14 for z in bs]); ec=np.std([z[2].sum() for z in bs]); sC=np.std([z[1] for z in bs],0); print(ARM[a],f'tau {tb:.2f}+-{pf[0]**-.5:.2f}  dev {dev:.0f}/{nE*nT-2*nE-nT+1}  12B/pulse {n12/NP:.2f}+-{en/NP:.2f}  non-12B 1.5-79 ms/pulse {ct.sum()/NP:.2f}+-{ec/NP:.2f} (5-20 ms: {ct[(T[:-1]>=5)&(T[1:]<=20)].sum()/NP:.2f}) cosmics/pulse window {K_.sum()/NB:.3f}'); print('   C(E)',Cs.round(4),'\n   +-  ',sC.round(4),'\n   B(E)',(Bs/Bs.sum()).round(4)); print('   c(t)/pulse/ms',(ct/np.diff(T)/NP).round(3)); np_[ARM[a]]=dict(Bs=Bs,Cs=Cs,sC=sC,ct=ct,H=H,M=M,K=K_,NP=NP,NB=NB,sB=np.std([z[0] for z in bs],0),sct=np.std([z[2] for z in bs],0)); out.append(dict(arm=ARM[a],tau=tb,tau_e=pf[0]**-.5,n12B=n12/NP,n12B_e=en/NP,cap=ct.sum()/NP,cap_e=ec/NP,dev=dev))
    pd.DataFrame(out).to_csv('et_yields.csv',index=False); import pickle; pickle.dump((e,T,np_),open('et.pkl','wb'))
