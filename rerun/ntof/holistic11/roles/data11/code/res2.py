"""res2.py TARGET -- resonance search with a free flight path (18.0-20.0 m, step .05) for 39 elements; known lines added first (3He: Br at 19.65 m). Toys for the global p. Then, at 19.65 m (capsule) and 19.9 m (chambers, scattered), signed fit of each element, and the
number of resonance pulses expected if the WHOLE unexplained part at 1-20 ms were captures in that element with the spectrum of the beam (thin)."""
import sys; import fine as f; from fine import *; from ear2_beam import flux
tg=sys.argv[1]; NT=int(sys.argv[2]) if len(sys.argv)>2 else 200; D=load(tg); N,Q,nb=count(D,FT); y=N.sum(0); L0=72.2985*19.5
PA=np.round(np.arange(18.,20.01,.05),2); lg=np.linspace(np.log(FT[0])-.2,np.log(FT[-1])+.2,60001); d=lg[1]-lg[0]; w=int(4*RES/d); ker=np.exp(-.5*(np.arange(-w,w+1)*d/RES)**2); ker/=ker.sum()
def cum(z): s=np.interp((L0/np.exp(lg))**2,EG,X[z]); return np.cumsum(np.convolve(s,ker,'same'))*d
CU={z:cum(z) for z in EL}; tp=lambda z,L:np.diff(np.interp(np.log(FT)-np.log(L/19.5),lg,CU[z]))/np.diff(np.log(FT))      # time = L x
KN_=dict(none=[x.split(':') for x in os.environ.get('KNOWN','').split(',') if x]).get(tg,[])
if tg!='none':
    for e in(35.8,53.7,101.,135.6,177.,239.,318.): use&=np.abs(np.log(TC_/(L0/e**.5*19.65/19.5)))>.045      # bromine lines of the capsule masked
f.use=use; smooth0=fit(y)[1]; kn_=[tp(z,float(L))*smooth0 for z,L in KN_]
def design(m): v=np.maximum(m,1); M=np.c_[(B,)+tuple(k/k.max()*m.mean() for k in kn_)]; W=(M/v[:,None]**.5)[use]; return v,M,W,np.linalg.qr(W)[0]
p0,m0,c0,_=fit(y,np.array(kn_).T if kn_ else None); v,M,W,Qm=design(m0); KEY=[(z,L) for z in EL for L in PA if not(z=='Br' and tg=='3He')]; TT=np.array([tp(z,L)*m0 for z,L in KEY]); TT/=TT[:,use].max(1)[:,None]; C=(TT/v**.5)[:,use]; C=C-(C@Qm)@Qm.T; n=(C**2).sum(1); good=n>1e-6*np.median(n)
def sc_(y): r=(y/v**.5)[use]; r=r-Qm@(Qm.T@r); return (C@r)/np.sqrt(n),(C@r)/n
s,a=sc_(y); s[~good]=0; r=(y-m0)[use]; print(tg,'Q %.0f'%Q,'chi2',round(c0,1),'ndf',use.sum()-M.shape[1])
S=pd.DataFrame(dict(el=[k[0] for k in KEY],L=[k[1] for k in KEY],s=s,a=a)); b=S.loc[S.groupby('el').s.idxmax()].sort_values('s',ascending=False); print(b.head(8).round(2).to_string(index=False))
rg=np.random.default_rng(3); mx=np.sort([np.where(good,sc_(rg.poisson(m0).astype(float))[0],0).max() for _ in range(NT)]); print('toys: max over elements and paths, median %.2f, 90 %% %.2f, 99 %% %.2f, largest %.2f'%(mx[NT//2],mx[int(.9*NT)],mx[int(.99*NT)],mx[-1]),'global p of the largest:',(mx>=s.max()).mean())
pd.DataFrame(dict(lo=FT[:-1],hi=FT[1:],n=y,model=m0)).to_csv(f'fine_{tg}.csv',index=False)
n_,e_=flux.per_pulse(); eg=np.sqrt(e_[1:]*e_[:-1]); ph=np.interp(EG,eg,n_/np.diff(np.log(e_))); dl=np.log(EG[1]/EG[0]); TE=(L0/EG**.5); MISS=dict(none=126.3,B4C=208.7,**{'3He':747.9})[tg]; O=[]
for z in EL:
    thr=X[z]*ph*dl; late=thr[(TE>1008)&(TE<20000)].sum()
    for L in(19.65,19.9):
        t=tp(z,L); t_=t*np.interp((L0/TC_)**2,EG,ph); ex=t_*np.diff(np.log(FT))*2; smp=fit(t_*1e0+1e-30)   # expected counts per bin for the thin sample: 2 d ln t = d ln E
        ex=ex/late*MISS*Q; c=(ex/v**.5)[use]; c=c-Qm@(Qm.T@c); nn=(c**2).sum(); rr=(y/v**.5)[use]; rr=rr-Qm@(Qm.T@rr); al=(c*rr).sum()/nn; pk=ex[use].sum()/Q if z=='-' else ex[np.abs(np.log(TC_)-np.log(TC_[np.argmax(np.where(use,t_/np.convolve(t_,np.ones(41)/41,'same'),0))]))<.03].sum()/Q; E_=(L0/TC_)**2; O.append(dict(target=tg,el=z,path=L,strength=al,expected_line=pk,err=nn**-.5,sig=al*nn**.5,excl95=max(al,0)+1.645*nn**-.5))
O=pd.DataFrame(O); O.to_csv(f'res2_{tg}.csv',index=False); pd.set_option('display.width',200); print(O[O.path==19.65].round(3).to_string(index=False))
