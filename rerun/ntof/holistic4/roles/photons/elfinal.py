"""elfinal.py -- the element fit with the errors of referee ref4c: common gain 2.5 % and 1 % per target, bend (gain changing with energy, 1.5 % at 8 MeV), width +-15 %; tails of the Geant4 mixture repaired. Primary range from 1 MeV and the one from 3 MeV, bin error 3 and 5 % -> elfinal.csv"""
import elfit as F,numpy as np,pandas as pd; from scipy.optimize import least_squares,nnls; from scipy.stats import chi2 as C2; EB,E2,reb=F.EB,F.E2,F.reb; c=(EB[1:]+EB[:-1])/2; Z=F.Z
sg=np.mean([np.sqrt(a*a*c+(b*c)**2) for a,b in F.AB],0); ex=sg*np.sqrt(1.15**2-1); from scipy.special import erf
W=np.diff(.5*(1+erf((EB[None]-c[:,None])/ex[:,None]/2**.5)),axis=1); W/=W.sum(1)[:,None]
def dat(p,g,b): d0,dp,dm=[Z[f'D_{p}_{k}'].sum((0,1)) for k in '0pm']; G=g+b*(c-3)/5; return reb(d0+(dp-dm)/.04*G+(dp+dm-2*d0)/2/.0004*G*G)
def fit(src,emin,s_,mix2=None,edge=True):
    u=E2[:-1]>=emin-1e-6; B={}
    for p in F.PER:
        n,v=Z[f'N_{p}'].sum(1); n=F.rep(p); h,vh=Z[f'H_{p}'].sum(1); e,ve=Z[f'E_{p}'].sum(1); f=float(edge); B[p]=(h,n+f*e,reb(v+vh+f*ve),None if src is None else n+f*e if src=='mix' else F.tmpl(src),reb(Z[f'V_{p}_0'].sum((0,1))))
    def S(q):
        r=[];A={}; wd=lambda t:reb(t+q[5]*(t@W-t))
        for i,p in enumerate(F.PER):
            h,n,v,x,vd=B[p]; d=dat(p,q[0]*.025+q[1+i]*.01,q[4]*.015); s=np.sqrt(vd+v+(s_*d)**2); M=[wd(h)]+([] if x is None else [wd(x)]); a,_=nnls((np.array(M)/s)[:,u].T,((d-wd(n))/s)[u]); r.append(((d-a@np.array(M)-wd(n))/s)[u]); A[p]=a
        return np.concatenate(r),A
    f=lambda q:np.r_[S(q)[0],q]; b=min((least_squares(f,np.r_[g,np.zeros(5)],diff_step=1e-2,x_scale=1.) for g in(-1.,.01,1.)),key=lambda r:r.cost); return 2*b.cost,3*u.sum()-3*(1+(src is not None)),b.x,S(b.x)[1]
O=[]
for em in(3.,1.):
    for s_ in(.03,.05):
        for s in[None,'mix']+list(F.EL):
            x,n,q,A=fit(s,em,s_); hd=(EB[:-1]>=3)&(EB[:-1]<7); t=None if s in(None,'mix') else F.tmpl(s)[hd].sum(); O.append(dict(emin=em,bin=s_,src=str(s),chi2=x,ndf=n,p=C2.sf(x,n),gain=2.5*q[0],bend=1.5*q[4],width=15*q[5],**{f'a_{p}':(A[p][1]*(t or 1) if len(A[p])>1 else 0) for p in F.PER},**{f'H_{p}':A[p][0] for p in F.PER}))
O=pd.DataFrame(O); O.to_csv('elfinal.csv',index=False); pd.set_option('display.width',220); print(O.round(3).to_string())
for s in('mix','Fe','Cl'): x,n,q,A=fit(s,3.,.05,edge=False); print('no lead edge, 5 %, from 3 MeV',s,round(x,1),n)
