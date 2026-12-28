"""final3.py -- FINAL, height y of the disc carried through -- B4C 12B: fast part measured / predicted. Primary cut 3.3 MeV, fixed on the board before. Toy over all errors; then 5 cuts together with a free energy shift; hypotheses. -> f/final2.csv, f/cuts.csv, f/lr.csv"""
import sys; sys.path.insert(0,'f'); import numpy as np,pandas as pd
from scipy.optimize import least_squares
CK=['3.3','4','5','6','7']; cv=np.array([3.3,4,5,6,7]); fm=lambda s:s.astype(str).str.replace('.0','',regex=False)
S=pd.read_csv('split.csv'); S=S[(S.cfg=='B4C')&(S.sel=='all')&(S.t0==6)].copy(); S['k']=fm(S.cut); A=pd.read_csv('f/accept_y.csv').groupby(['sample','cut']).p1000.sum().unstack(0)/1e3; A.index=[str(x).replace('.0','') for x in A.index]
P=pd.read_csv('f/pred_map.csv'); P=P[P.ang==180].sort_values('d'); pi=lambda d,k:np.interp(d,P.d,P[k])
x=S.pivot(index='k',columns='ref',values='x').loc[CK]; ex=S.pivot(index='k',columns='ref',values='ex').loc[CK].mean(axis=1).to_numpy(); xm=x.mean(axis=1).to_numpy(); dref=(x['3Hew']-x['prod']).abs().to_numpy()/2; A12=S[S.ref=='3Hew'].set_index('k').loc[CK].A12.to_numpy(); sl=-np.gradient(np.log(A12),cv)*cv
no=np.array([.160,.170,.178,.171,.165]); en=np.array([.020,.022,.027,.036,.06]); LI=.006; EQ=1.06
YG=[-260,-100,-45,-15]; F0=pd.read_csv('f/accept.csv').groupby(['sample','cut']).p1000.sum().unstack(0); dF=(F0.F31a/F0.F21a).to_dict(); dS=(F0.S31a/F0.S21a).to_dict(); fk=[float(c) for c in CK]; dF={str(k):v for k,v in dF.items()}; dS={str(k):v for k,v in dS.items()}
gd=lambda T,c:T.get(c,T.get(str(float(c))))
af=lambda d,i,y:np.interp(y,YG,[A.loc[CK[i],k] for k in('Fy-260','Fy-100','F21a','Fy-15')])*(1+(gd(dF,CK[i])-1)*(d-21)/10.4*YD)
as_=lambda d,i,y:np.interp(y,YG,[A.loc[CK[i],k] for k in('Sy-260','Sy-100','S21a','Sy-15')])*(1+(gd(dS,CK[i])-1)*(d-21)/10.4*YD)
YD=1.  # effect of the distance taken from the runs at 21 and 31.4 mm, y=-45; EQ=1.06
def toy(d0,ed,y,n=60000,seed=1,i=0,sc=.015,thy=True):
    g=np.random.default_rng(seed); Y=y(g,n); d=np.clip(g.normal(d0,ed,n),12,41); z=lambda s:g.normal(0,s,n)
    X=(xm[i]+z(np.hypot(ex[i],dref[i])))*np.exp(-sl[i]*z(sc))-no[i]-z(en[i])-LI-z(.006); eff=(1+z(np.sqrt(.05**2+.02**2+.01**2)))*(1+z(.075))/NORM; T=X*A12[i]
    b11=pi(d,'b11')*EQ*(1+z(.08)); N=T/eff; Nf=(N-b11*as_(d,i,Y))/af(d,i,Y); tot=Nf+b11
    pred=(pi(d,'disc')*(1+z(np.hypot(.04,.04)))+pi(d,'plate')*(1+z(.22))+pi(d,'ring')*(1+z(.5))); k=np.exp(z(.15)) if thy else 1.
    return tot,Nf,pred,b11,Nf/pred*(1/k),d

NORM=.927   # mean of my absolute normalisation (capsule 1135 decays) and the campaign one (970); half the difference = 7.5 % is the error
q=lambda v:np.quantile(v,[.025,.16,.5,.84,.975]); rows=[]; fix=lambda v:(lambda g,n:np.full(n,float(v))); PH=lambda g,n:np.clip(g.normal(-45,25,n),-260,-15)
TRK=eval(sys.argv[1]) if len(sys.argv)>1 else None   # (y, error) from the tracks
Ys={'y -15':fix(-15),'y -45':fix(-45),'y -100':fix(-100),'y -260':fix(-260),'photo -45 +- 25':PH}
if TRK: Ys['tracks %g +- %g'%TRK]=lambda g,n:np.clip(g.normal(*TRK,n),-260,-15)
pdf=lambda m,s,v:np.mean(np.exp(-.5*((m-v)/s)**2)); g=np.random.default_rng(9); K=np.exp(g.normal(0,.15,300000)); Z=1.97*np.exp(g.normal(0,.15,300000))
for nm,y in Ys.items():
    t,nf,p,b,r,d=toy(22.3,2.4,y); Q=q(r); _,nf0,_,_,r0,_=toy(22.3,2.4,y,thy=False); m,s=np.median(r0),r0.std(); yv=y(np.random.default_rng(4),4000).mean()
    a_f=np.array([af(22.3,i,yv) for i in range(5)]); a_s=np.array([as_(22.3,i,yv) for i in range(5)]); b0=pi(22.3,'b11')*EQ; pr=pi(22.3,'fast'); Nc=((xm-no-LI)*A12*NORM-b0*a_s)/a_f
    Cn=np.outer(en,en)*.6+np.diag(en**2*.4); Cs=np.array([[ex[min(i,j)]*ex[max(i,j)]*np.sqrt(A12[max(i,j)]/A12[min(i,j)]) for j in range(5)] for i in range(5)]); L=np.linalg.inv(np.linalg.cholesky(Cn+Cs+np.diag(dref**2)))
    def res(p,sig): return np.r_[L@(xm-(no+LI+(p[0]*a_f+b0*a_s)/A12/NORM)*np.exp(sl*p[1])),p[1]/sig]
    o=least_squares(res,[200,0],args=(1e-6,),x_scale=[100,.01]); o2=least_squares(res,[200,0],args=(.015,),x_scale=[100,.01]); V=np.linalg.inv(o2.jac.T@o2.jac)
    rows.append(dict(height=nm,acc_f=af(22.3,0,yv)*1e3,total=t.mean(),e_total=t.std(),b11=b.mean(),fast=nf.mean(),e_fast=nf.std(),pred=p.mean(),ratio=Q[2],lo68=Q[1],hi68=Q[3],lo95=Q[0],hi95=Q[4],LR1_197=pdf(m,s,K)/pdf(m,s,Z),cuts=' '.join(f'{v:.0f}' for v in Nc),chi2_noshift=2*o.cost,chi2_shift15=2*o2.cost,shift=o2.x[1],ratio5cuts=o2.x[0]/pr,e5=V[0,0]**.5/pr))
F=pd.DataFrame(rows); F.to_csv('f/final3.csv',index=False); print(F.round(2).T.to_string())
