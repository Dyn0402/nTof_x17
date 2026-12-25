"""q3.py -- single-arm triggers (runs >= 84) incl. the zero-hit ones, dead-time corrected, per 1e12 p: fraction with a gated track in the firing arm against time; 12B component from a fit a*exp(-t/29.14)+c over 28-74 ms;
chamber yield = tracked/all of the 12B component / 0.92 (Geant4 12B acceptance); time dependence of the yield from plastic > 8 MeV (above every capture). -> q3_time.csv, q3_12b.csv"""
import numpy as np,pandas as pd
from un2 import R,E,D,P,dt,tm,TAU
Z=pd.read_parquet('zero.parquet'); Z=Z[Z.run>=84]; L=pd.read_csv('livetime.csv'); lf=np.array([(g:=L[(L.lo>=a-1e-6)&(L.hi<=b+1e-6)]).k_all.sum()/(g.rate_kHz*g.ms_total).sum() for a,b in zip(E[:-1],E[1:])]); zr=np.histogram(Z.t_ms,E)[0]/lf/P/dt
ZA=pd.read_csv('zero_arm.csv'); sh=ZA.arm.value_counts(normalize=True).sort_index().to_numpy(); print('zero shares',sh.round(3)); FA=dict(A=.924,B=.915,C=.92,D=.925); T=[];O=[]; fit=E[:-1]>=28
def ex(y,e,m=fit): M=np.c_[D,np.ones(len(D))][m]/e[m,None]; C=np.linalg.inv(M.T@M); return C@M.T@(y[m]/e[m]),C
for i,a in enumerate('ABCD'):
    r1,e1=[x[:,0] for x in R(f'{a}|1|n')]; r0,e0=[x[:,0] for x in R(f'{a}|0|n')]; z=zr*sh[i]; al=r1+r0+z; ea=np.hypot(e1,e0)+1e-9; p1,C1=ex(r1,e1); pa,Ca=ex(al,ea); eff=p1[0]/pa[0]; se=eff*np.hypot(C1[0,0]**.5/p1[0],Ca[0,0]**.5/pa[0]); chi=(((al-pa[0]*D-pa[1])/ea)[fit]**2).sum(); O.append(dict(arm=a,all12B_at0=pa[0],trk12B_at0=p1[0],cosm_all_Hz=pa[1],cosm_trk_Hz=p1[1],frac12B=eff,err=se,yield_over_acc=eff/FA[a],yerr=se/FA[a],chi2=chi,ndf=fit.sum()-2))
    h1,s1=[x[:,0] for x in R(f'{a}|1|hi')]; q,Cq=ex(h1,s1); ev=(h1-q[1])/(q[0]*D); ee=np.hypot(s1,Cq[1,1]**.5)/(q[0]*D)
    cap1=r1-p1[0]*D-p1[1]; capa=al-pa[0]*D-pa[1]; T.append(pd.DataFrame(dict(arm=a,lo=E[:-1],hi=E[1:],all=al,trk=r1,frac=r1/al,frac_err=np.sqrt(r1/al*(1-r1/al))*ea/al,b12=pa[0]*D,cosmic=pa[1],rest_all=capa,rest_trk=cap1,rest_all_e=np.hypot(ea,.01*pa[0]*D),rest_trk_e=np.hypot(e1,.01*p1[0]*D),hi_eff=ev,hi_eff_e=ee)))
O=pd.DataFrame(O); O.to_csv('q3_12b.csv',index=False); T=pd.concat(T); T['f_rest']=T.rest_trk/T.rest_all; T.to_csv('q3_time.csv',index=False); print(O.round(3).to_string())
for c in('frac','hi_eff','hi_eff_e','rest_all','rest_trk','f_rest'): print(c); print(T.pivot(index='arm',columns='lo',values=c).round(3).to_string())
# by position and energy, late (45-74 ms), as recorded
for a in 'ABCD':
    g1,g0=[(R(f'{a}|{s}|g')[0][E[:-1]>=45]*np.diff(E)[E[:-1]>=45,None]).sum(0) for s in(1,0)]; print(a,'late fraction by group(rows) x bar',(g1/(g1+g0)).reshape(4,2).round(3).tolist()); p1,p0=[(R(f'{a}|{s}|P')[0][E[:-1]>=45]*np.diff(E)[E[:-1]>=45,None]).sum(0) for s in(1,0)]; print('   by plastic MeV 3-4,4-5,5-6,6-7,7-8,8-10,10+',[round(p1[x:y].sum()/(p1[x:y].sum()+p0[x:y].sum()),3) for x,y in((6,8),(8,10),(10,12),(12,14),(14,16),(16,20),(20,40))])
