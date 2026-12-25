"""Follow-ups on et.py: (a) extra constant with the 12B spectrum (8Li, 840 ms) at tau = 29.14; (b) 9-12 MeV early excess: pile-up (prop. to intensity^2) or a real source (prop. to protons): dedicated against parasitic pulses."""
import pickle; from et import *
e,T,R=pickle.load(open('et.pkl','rb')); dT=np.diff(T)
tot=0
print('(a)')
for a in 'ABCD':
    r=R[a]; H,K_=r['H'],r['K']; NB=r['NB']
    def run(tau,L,n=1500):
        b=tau*(np.exp(-T[:-1]/tau)-np.exp(-T[1:]/tau))+L*dT*np.exp(0); ct=np.maximum(r['ct'],1e-3).copy(); Bs=r['Bs'].copy(); Cs=r['Cs'].copy()
        for _ in range(n):
            M=np.outer(Bs,b)+np.outer(Cs,ct)+K_; q=H/M; Bs*=(q@b)/b.sum(); M=np.outer(Bs,b)+np.outer(Cs,ct)+K_; q=H/M; ct*=(Cs@q); M=np.outer(Bs,b)+np.outer(Cs,ct)+K_; q=H/M; Cs*=(q@ct)/ct.sum(); Cs/=Cs.sum()
        M=np.outer(Bs,b)+np.outer(Cs,ct)+K_; return Bs.sum(),2*np.sum(M-H+np.where(H>0,H*np.log(np.maximum(H,1e-9)/M),0))
    Ls=np.array([-.02,0,.02,.04,.07,.1]); z=[run(29.14,l) for l in Ls]; p=np.polyfit(Ls,[v[1] for v in z],2); l0=-p[1]/2/p[0]; el=p[0]**-.5; B0=np.interp(l0,Ls,[v[0] for v in z]); print(a,'extra constant %.1f+-%.1f Hz (per bunch, P>3.3)'%(l0*B0/NB*1e3,el*B0/NB*1e3),'dev at 0 %.0f, at best %.0f'%(z[1][1],np.polyval(p,l0)),'12B/pulse then %.2f'%(B0*29.14/r['NP']))
print('(b) per 7e12 p')
D,B=load3(); D2,B2=load(); D=pd.concat([D,D2]); B=pd.concat([B[['run','bunch','q']],B2[['run','bunch','q']]]); c,Tc=cosm(); B['cls']=np.where(B.q>6e12,'ded','par'); D=D.merge(B[['run','bunch','q','cls']].drop_duplicates(['run','bunch']),on=['run','bunch'])
for lo,hi in((3.3,7),(8.3,9),(9,12),(12,16)):
  for t0,t1 in((1.5,5),(5,12),(30,79)):
    o=[]
    for k in('ded','par'):
        n=((D.cls==k)&(D.P>=lo)&(D.P<hi)&(D.t>=t0)&(D.t<t1)).sum(); b=B[B.cls==k]; kc=((c.P>=lo)&(c.P<hi)).sum()/Tc*(t1-t0)*len(b); q=b.q.sum()/7e12; b12=0
        if t0<20: L=((D.cls==k)&(D.P>=lo)&(D.P<hi)&(D.t>=30)&(D.t<79)).sum()-((c.P>=lo)&(c.P<hi)).sum()/Tc*49*len(b); b12=L*(np.exp(-t0/29.14)-np.exp(-t1/29.14))/(np.exp(-30/29.14)-np.exp(-79/29.14))
        o+=[(n-kc-b12)/q,n**.5/q]
    print(f'{lo}-{hi} MeV {t0}-{t1} ms: ded {o[0]:.4f}+-{o[1]:.4f} par {o[2]:.4f}+-{o[3]:.4f} ratio {o[0]/o[2]:.2f}+-{abs(o[0]/o[2])*np.hypot(o[1]/o[0],o[3]/o[2]):.2f}   (<q> ded/par {B[B.cls=="ded"].q.mean()/B[B.cls=="par"].q.mean():.2f})')
