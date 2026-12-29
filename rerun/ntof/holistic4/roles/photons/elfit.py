"""elfit.py -- element fit of the early plastic spectra with the tube law: three targets together, hydrogen free, gain free inside its error, one extra source with a free amount per target -> elfit.csv, elneed.csv, fig_elfit.png
variants: spec bare/deep(40 g/cm2) | response iso/front | lead edge on/off | bin error 3/5 % | range from 1 or 3 MeV | amounts free per target or tied to the missing non-hydrogen of Geant4 (mixture)"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/xs/cap'); import spectra as S; from scipy.optimize import least_squares,nnls; from scipy.stats import chi2 as C2
Z=np.load('elspec.npz'); EB=Z['EB']; PER=('none','B4C','3He'); AB=Z['ab']; mid=S.mid; DD=np.arange(.05,13,.1)
def fold(f):
    r=np.loadtxt(f,delimiter=','); Eg=r[:,0]; R=r[:,1:]; G=np.zeros((len(mid),130)); ga=np.interp(mid,Eg,np.arange(len(Eg))); lo=np.minimum(ga.astype(int),len(Eg)-2); w=np.clip(ga-lo,0,1)
    for i,m in enumerate(mid):
        if m<.4: continue
        for k,v in((lo[i],1-w[i]),(lo[i]+1,w[i])): sc=m/Eg[k]; G[i]+=v*np.interp(DD/sc,DD,R[k])/sc
    from scipy.special import erf; M=np.zeros((130,len(EB)-1))
    for a,b in AB: s=np.sqrt(a**2*DD+(b*DD)**2); c=.5*(1+erf((EB[None]-DD[:,None])/s[:,None]/2**.5)); M+=np.diff(c,axis=1)/8
    return G@M
RS={k:fold(f'resp_{k}.csv') for k in('iso','front')}; mu=np.interp(mid,[.3,.5,1,1.5,2,3,4,5,6,8,10,12],[.107,.0871,.0637,.0519,.0448,.0365,.0319,.029,.0270,.0246,.0231,.0222])
EL=dict(Al=13,Fe=26,Cu=29,Ni=28,Cr=24,N=7,Cl=17,Si=14,Mn=25); SP={e:S.natural(z,S.CG)[0] for e,z in EL.items()}
def tmpl(e,resp='iso',deep=False): return (SP[e]*(np.exp(-40*mu) if deep else 1.))@RS[resp]
REP=(5,6,7,11,14,19,20,24,25,26,28,29); RT={z:S.natural(z,S.CG)[0]@RS['iso'] for z in REP}
reb=lambda x:x.reshape(x.shape[:-1]+(-1,2)).sum(-1); E2=EB[::2]
def dat(p,g): d0,dp,dm=[Z[f'D_{p}_{k}'].sum((0,1)) for k in '0pm']; return d0+(dp-dm)/.04*g+(dp+dm-2*d0)/2/.0004*g*g
def rep(p):
    """Geant4 non-hydrogen with the photon tails repaired: every element but Al is replaced by its folded ENSDF spectrum with the counts of Geant4 at 2-5 MeV (above 5 MeV the weights of xs cannot create lines that 11.2.1 never emits, e.g. Cu 7.9 MeV)"""
    n=Z[f'N_{p}'].sum(1)[0].copy(); k=(EB[:-1]>=2)&(EB[:-1]<5); u=EB[:-1]>=2
    for z in REP:
        t=RT[z]; m=Z[f'Z{z}_{p}'].sum(1)[0]; n[u]+=(t*m[k].sum()/t[k].sum()-m)[u]
    return n
def fit(src,edge=True,tail=False,sys_=.03,emin=1.,resp='iso',deep=False,gain=True,part=None):
    use=(E2[:-1]>=emin-1e-6); B={}
    for p in PER:
        n,v=Z[f'N_{p}'].sum(1); n=rep(p) if tail else n; h,vh=Z[f'H_{p}'].sum(1); e,ve=Z[f'E_{p}'].sum(1); f=1. if edge else 0.; x=n+f*e if src=='mix' else (None if src is None else tmpl(src,resp,deep)); B[p]=(reb(h),reb(n+f*e),reb(v+vh+f*ve),None if x is None else reb(x),reb(Z[f'V_{p}_0'].sum((0,1))))
    def solve(par):
        r=[];A={}
        for i,p in enumerate(PER):
            h,n,v,x,vd=B[p]; d=reb(dat(p,par[0]+par[1+i])); s=np.sqrt(vd+v+(sys_*d)**2); M=np.array([h]+([x] if x is not None else [])); a,_=nnls((M/s)[:,use].T,((d-n)/s)[use]); q=a@M+n; r.append(((d-q)/s)[use]); A[p]=(a,d,s,q,n,x)
        return np.concatenate(r),A
    f=lambda par:np.r_[solve(par)[0],par[0]/.02,par[1:]/.015]
    if gain: b=min((least_squares(f,np.full(4,s),diff_step=1e-3,x_scale=.01) for s in(-.01,0.,.01)),key=lambda r:r.cost); par=b.x
    else: par=np.zeros(4)
    c=(f(par)**2).sum(); r,A=solve(par); ndf=3*use.sum()-3*(1+(src is not None)); return c,ndf,par,A
if __name__=='__main__':
    for e in('Al','Fe','Cu','Si'):       # closure of the folded templates against the room simulation (photons already weighted to ENSDF)
        t=reb(tmpl(e)); d=reb(tmpl(e,deep=True)); m,v=Z[f'Z{EL[e]}_3He'].sum(1); m=reb(m); k=(E2[:-1]>=3)&(E2[:-1]<7); print('shape',e,'room 3He',{f'{a}-{b}':'%.2f'%(m[(E2[:-1]>=a)&(E2[:-1]<b)].sum()/m[k].sum()) for a,b in((1,2),(3,5),(5,7),(7,9))},'folded',['%.2f'%(t[(E2[:-1]>=a)&(E2[:-1]<b)].sum()/t[k].sum()) for a,b in((1,2),(3,5),(5,7),(7,9))],'deep',['%.2f'%(d[(E2[:-1]>=a)&(E2[:-1]<b)].sum()/d[k].sum()) for a,b in((1,2),(3,5),(5,7),(7,9))],'events',int(m.sum()**2/reb(v).sum()))
    for p in PER:
        n,e,h=[Z[f'{q}_{p}'].sum(1)[0] for q in 'NEH']; r=rep(p); d=Z[f'D_{p}_0'].sum((0,1)); print(p,'data/Geant4 before -> with repaired tails',{f'{a}-{b}':'%.2f -> %.2f (+%.0f pulses)'%((lambda w:(d[w].sum()/(n+e+h)[w].sum(),d[w].sum()/(r+e+h)[w].sum(),(r-n)[w].sum()))((EB[:-1]>=a)&(EB[:-1]<b))) for a,b in((3,5),(5,7),(7,9),(3,7))})
    V=[('primary',{}),('no gain freedom',dict(gain=False)),('5 % bins',dict(sys_=.05)),('no lead edge',dict(edge=False)),('behind 40 g/cm2',dict(deep=True)),('normal incidence',dict(resp='front')),('from 3 MeV',dict(emin=3.)),('tails repaired',dict(tail=True)),('tails, 3 MeV',dict(tail=True,emin=3.)),('tails, 3 MeV, front',dict(tail=True,emin=3.,resp='front')),('tails, 3 MeV, no lead',dict(tail=True,emin=3.,edge=False)),('tails, 5 %',dict(tail=True,sys_=.05)),('no lead edge, 5 %',dict(edge=False,sys_=.05)),('40 g/cm2, 5 %',dict(deep=True,sys_=.05))]; O=[]
    for nm,k in V:
        for s in [None,'mix']+list(EL):
            c,n,par,A=fit(s,**k); hd=(E2[:-1]>=3)&(E2[:-1]<7); hi=(E2[:-1]>=7)&(E2[:-1]<9); o=dict(variant=nm,src=str(s),chi2=c,ndf=n,p=C2.sf(c,n),gain=100*par[0])
            for i,p in enumerate(PER): a,d,_,q,g,x=A[p]; o.update({f'g_{p}':100*(par[0]+par[1+i]),f'H_{p}':a[0],f'amt_{p}':a[1] if len(a)>1 else 0,f'hard_{p}':(a[1]*x[hd].sum() if len(a)>1 else 0),f'r79_{p}':d[hi].sum()/q[hi].sum(),f'r57_{p}':d[(E2[:-1]>=5)&(E2[:-1]<7)].sum()/q[(E2[:-1]>=5)&(E2[:-1]<7)].sum()})
            O.append(o)
    O=pd.DataFrame(O); O.to_csv('elfit.csv',index=False); pd.set_option('display.width',260); print(O.pivot(index='src',columns='variant',values='chi2').round(0)[[v[0] for v in V]].to_string()); print(O.groupby('variant').ndf.last().to_dict()); print(O[O.variant.isin(['tails, 3 MeV'])].drop(columns=['ndf']).round(2).to_string())
