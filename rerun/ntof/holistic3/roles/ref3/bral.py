"""Br/Al atoms on the beam: run 224600 (own reduction, 4 arms, > 25 mV) and flight's two runs. Thin samples, equal efficiency per capture assumed."""
from height import *; import uproot
h=uproot.open('/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2']; fv,fe=h.to_numpy(); phi=lambda E:np.interp(E,np.sqrt(fe[1:]*np.maximum(fe[:-1],1e-9)),fv)
def I(n,a,b): E,s=rd(n); g=np.geomspace(a,b,60001); return np.trapezoid(np.interp(g,E,s),np.log(g))
E,S=rd('13_27_Aluminum'); d,p=spread(5900); IA=I('13_27_Aluminum',5700,6100); print('I Al',IA,'I Br',[I(RES[i][0],RES[i][2]*.95,RES[i][2]*1.05)*(.507 if RES[i][1]==79 else .493) for i in (0,2,3)])
def al(Y,TE,pr,t0):
    n=8 if len(TE)<6000 else 16; v,T=reb(Y,TE,14.5,23,n); B=design(T,3); o=[]
    for H in (19.657,):
        vv=(H+d)[:,None]/(T[None]-t0+H/299.792458); En=939.565e6*(1/np.sqrt(1-(vv/299.792458)**2)-1); s=(p[:,None]*np.where((En>5e3)&(En<7e3),np.interp(En,E,S),0)).sum(0); s/=s.max(); w=1/np.sqrt(np.maximum(v,1)); D=np.c_[B,s]*w[:,None]; Q=np.linalg.pinv(D.T@D); c=Q@D.T@(v*w); o.append((c[-1]*s.sum()/pr,Q[-1,-1]**.5*s.sum()/pr,((v*w-D@c)**2).sum(),len(v)-6))
    return o[0]
def br(Y,TE,pr,i):
    v,T=reb(Y,TE,*WIN[i],4); B=design(T,4); s=tem(i,19.657,0,T); w=1/np.sqrt(v); D=np.c_[B,s]*w[:,None]; Q=np.linalg.pinv(D.T@D); c=Q@D.T@(v*w); return c[-1]*s.sum()/pr
S6=[]
for a0 in (4,5):
    Y,TE=load(224600,['PSSA','PSSB','PSSC','PSSD'],a0); z=np.load('h_224600_PSSA.npz'); pr=z['P'].sum()/7e12
    S6.append(('224600 >%d mV'%z['AE'][a0],Y,TE,pr))
for r in ('224570','224672'):
    z=np.load(f'../flight/d/f_{r}.npz'); S6.append((r,sum(z[k].sum(0)[:,6:16].sum(1) for k in z.files if k[:5]=='H_PSS'),z['TE']/1e3,z['prot'].sum()/7e12))
for nm,Y,TE,pr in S6:
    b=[br(Y,TE,pr,i) for i in (0,2,3)]; k=[x/phi(RES[i][2])/(I(RES[i][0],RES[i][2]*.95,RES[i][2]*1.05)*(.507 if RES[i][1]==79 else .493)) for x,i in zip(b,(0,2,3))]
    for t0 in (0,-.06):
        a=al(Y,TE,pr,t0); q=a[0]/phi(5900)/IA; print(nm,'pulses %.0f'%pr,'Br',np.round(b,2),f'Al {a[0]:.2f}+-{a[1]:.2f} chi2 {a[2]:.0f}/{a[3]} (t0 {t0}) Br/Al',np.round(np.array(k)/q,4),'+-%.0f%%'%(100*a[1]/a[0]))
