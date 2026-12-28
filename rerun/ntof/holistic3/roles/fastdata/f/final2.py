"""final2.py -- FINAL B4C 12B: fast part measured / predicted. Primary cut 3.3 MeV, fixed on the board before. Toy over all errors; then 5 cuts together with a free energy shift; hypotheses. -> f/final2.csv, f/cuts.csv, f/lr.csv"""
import sys; sys.path.insert(0,'f'); import numpy as np,pandas as pd
from scipy.optimize import least_squares
CK=['3.3','4','5','6','7']; cv=np.array([3.3,4,5,6,7]); fm=lambda s:s.astype(str).str.replace('.0','',regex=False)
S=pd.read_csv('split.csv'); S=S[(S.cfg=='B4C')&(S.sel=='all')&(S.t0==6)].copy(); S['k']=fm(S.cut); A=pd.read_csv('f/accept.csv').groupby(['sample','cut']).p1000.sum().unstack(0)/1e3; A.index=[str(x).replace('.0','') for x in A.index]
P=pd.read_csv('f/pred_map.csv'); P=P[P.ang==180].sort_values('d'); pi=lambda d,k:np.interp(d,P.d,P[k])
x=S.pivot(index='k',columns='ref',values='x').loc[CK]; ex=S.pivot(index='k',columns='ref',values='ex').loc[CK].mean(axis=1).to_numpy(); xm=x.mean(axis=1).to_numpy(); dref=(x['3Hew']-x['prod']).abs().to_numpy()/2; A12=S[S.ref=='3Hew'].set_index('k').loc[CK].A12.to_numpy(); sl=-np.gradient(np.log(A12),cv)*cv
no=np.array([.160,.170,.178,.171,.165]); en=np.array([.020,.022,.027,.036,.06]); LI=.006
af=lambda d,i:np.interp(d,[21,31.4],[A.loc[CK[i],'F21a'],A.loc[CK[i],'F31a']]); as_=lambda d,i:np.interp(d,[21,31.4],[A.loc[CK[i],'S21a'],A.loc[CK[i],'S31a']]); EQ=1.06
def toy(d0,ed,n=60000,seed=1,i=0,sc=.015,thy=True):
    g=np.random.default_rng(seed); d=np.clip(g.normal(d0,ed,n),12,41); z=lambda s:g.normal(0,s,n)
    X=(xm[i]+z(np.hypot(ex[i],dref[i])))*np.exp(-sl[i]*z(sc))-no[i]-z(en[i])-LI-z(.006); eff=1+z(np.sqrt(.05**2+.02**2+.01**2)); T=X*A12[i]
    b11=pi(d,'b11')*EQ*(1+z(.08)); N=T/eff; Nf=(N-b11*as_(d,i))/af(d,i); tot=Nf+b11
    pred=(pi(d,'disc')*(1+z(np.hypot(.04,.04)))+pi(d,'plate')*(1+z(.22))+pi(d,'ring')*(1+z(.5))); k=np.exp(z(.15)) if thy else 1.
    return tot,Nf,pred,b11,Nf/pred*(1/k),d
q=lambda v:np.quantile(v,[.025,.16,.5,.84,.975]); rows=[]
for nm,d0,ed in(('photo and 478 keV together',22.3,2.4),('photo alone',21,5),('478 keV alone',22.7,2.7),('old place, for comparison',31.4,1.3)):
    for thy in(True,False):
        t,nf,p,b,r,d=toy(d0,ed,thy=thy); Q=q(r); rows.append(dict(place=nm,prediction_error='with 15 % (EAR1, flux, shape)' if thy else 'without',total=t.mean(),e_total=t.std(),fast=nf.mean(),e_fast=nf.std(),pred=p.mean(),b11=b.mean(),ratio=Q[2],lo68=Q[1],hi68=Q[3],lo95=Q[0],hi95=Q[4]))
F=pd.DataFrame(rows); F.to_csv('f/final2.csv',index=False); print(F.round(2).to_string())
# all cuts, d = 22.3
d=22.3; b=pi(d,'b11')*EQ; pr=pi(d,'fast'); a_f=np.array([af(d,i) for i in range(5)]); a_s=np.array([as_(d,i) for i in range(5)]); Nc=((xm-no-LI)*A12-b*a_s)/a_f; eN=np.hypot(ex,en)*A12/a_f
Cn=np.outer(en,en)*.6+np.diag(en**2*.4); n_=ex**2; Cs=np.array([[ex[min(i,j)]*ex[max(i,j)]*np.sqrt(A12[max(i,j)]/A12[min(i,j)]) for j in range(5)] for i in range(5)]); C=Cn+Cs+np.diag(dref**2); L=np.linalg.inv(np.linalg.cholesky(C))
def res(p,sig): N,s=p; m=(no+LI+(N*a_f+b*a_s)/A12)*np.exp(sl*s); return np.r_[L@(xm-m),s/sig]
print('cuts: N_fast',np.round(Nc).tolist(),'+-',np.round(eN).tolist(),'ratio',np.round(Nc/pr,2).tolist()); cu=[]
for lab,sig in(('no shift',1e-6),('shift within 1.5 %',.015),('shift free',1.)):
    o=least_squares(res,[200,0],args=(sig,),x_scale=[100,.01]); V=np.linalg.inv(o.jac.T@o.jac); cu.append(dict(fit=lab,N_fast=o.x[0],eN=V[0,0]**.5,ratio=o.x[0]/pr,e=V[0,0]**.5/pr,shift=o.x[1],eshift=V[1,1]**.5,chi2=2*o.cost)); 
pd.DataFrame(cu).to_csv('f/cuts.csv',index=False); print(pd.DataFrame(cu).round(3).to_string())
# likelihoods: prediction error k is common to the capsule and the disc
t,nf,p,b_,r,_=toy(22.3,2.4,n=200000,seed=5,thy=False); m,s=np.median(r),r.std(); g=np.random.default_rng(9); n=400000; pdf=lambda mu:np.mean(np.exp(-.5*((m-mu)/s)**2)); k=np.exp(g.normal(0,.15,n)); out=[]
for lab,ecap in(('capsule 1.97 +- 15 % own error',.15),('capsule 1.97 exact',.0),('capsule 1.97 +- 22 %',.22)):
    h2=pdf(1.97*np.exp(g.normal(0,ecap,n))); h1=pdf(k); out.append(dict(case=lab,meas=m,s=s,L_ratio1=h1,L_ratio197=h2,LR_1_over_197=h1/h2))
h1x=pdf(np.ones(n)); out.append(dict(case='both exact',meas=m,s=s,L_ratio1=h1x,L_ratio197=pdf(1.97*np.ones(n)),LR_1_over_197=h1x/pdf(1.97*np.ones(n))))
O=pd.DataFrame(out); O.to_csv('f/lr.csv',index=False); print(O.round(3).to_string())
