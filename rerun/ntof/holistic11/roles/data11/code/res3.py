"""res3.py -- single lines at the set-up (path 19.65 m and 19.9 m): area in hard pulses per 7e12 p with its error, 95 % limit, and the area expected if the whole unexplained part at 1-20 ms were that element, thin, in neutrons with the spectrum of the beam.
Known lines in the smooth part: Ag 18.05, Ag 18.75, Cu 18.1 m (no target) ; bromine lines masked (3He)."""
import os; os.environ['KN']=os.environ.get('KN','6')
import fine as f; from fine import *; from ear2_beam import flux
L0=72.2985*19.5; MISS=dict(none=126.3,B4C=208.7,**{'3He':747.9}); MAIN=dict(Cl=398,Mn=337,Cu=579,W=18.8,Ag=5.19,Co=132,Bi=801,Br=35.8,Fe=1151,K=1108,Cr=1626,Sb=21.4,Cd=120,In=1.457,Ta=4.28,Au=4.9,Al=5904,Zn=224,Mo=44.6,Sn=111.2,Ba=24.2,Hg=33.5,Ca=2881,Si=2235,Na=2850)
n_,e_=flux.per_pulse(); eg=np.sqrt(e_[1:]*e_[:-1]); ph=np.interp(EG,eg,n_/np.diff(np.log(e_))); dl=np.log(EG[1]/EG[0]); TE=L0/EG**.5; lg=np.linspace(np.log(FT[0])-.2,np.log(FT[-1])+.2,60001); d=lg[1]-lg[0]; w=int(4*RES/d); ker=np.exp(-.5*(np.arange(-w,w+1)*d/RES)**2); ker/=ker.sum(); O=[]
for tg in RUNS:
    D=load(tg); N,Q,nb=count(D,FT); y=N.sum(0); use=TC_>10
    if tg!='none':
        for e in(35.8,53.7,101.,135.6,177.,239.,318.): use&=np.abs(np.log(TC_/(L0/e**.5*19.65/19.5)))>.045
    f.use=use
    def line(z,E0,L):
        s=np.where(np.abs(np.log(EG/E0))<(.10 if z!='Ag' else .2),X[z],0); q=np.interp((L0/np.exp(lg))**2,EG,s); c=np.cumsum(np.convolve(q,ker,'same'))*d; return np.diff(np.interp(np.log(FT)-np.log(L/19.5),lg,c))
    s0=fit(y)[1]; kn_=[line('Ag',5.19,18.05),line('Ag',5.19,18.75),line('Cu',579,18.1)] if tg=='none' else []; kn_=[k/k.max()*y.max() for k in kn_]; _,m,c0,_=fit(y,np.array(kn_).T if kn_ else None); v=np.maximum(m,1); M=np.c_[(B,)+tuple(kn_)]; Qm=np.linalg.qr((M/v[:,None]**.5)[use])[0]; r=((y-m)/v**.5)[use]
    for z,E0 in MAIN.items():
        for L in(19.65,19.9):
            t=line(z,E0,L); cv=t[use].sum()/max(t.sum(),1e-30); t=t/t.sum(); c=(t/v**.5)[use]; c=c-Qm@(Qm.T@c); n=(c**2).sum(); a=(c@r)/n; e=n**-.5*max(1,(c0/(use.sum()-M.shape[1]))**.5); thr=X[z]*ph*dl; q=np.abs(np.log(EG/E0))<.1; ex=thr[q].sum()/thr[(TE>1008)&(TE<20000)].sum()*MISS[tg]; O.append(dict(target=tg,el=z,E_eV=E0,path_m=L,t_us=L0/E0**.5*L/19.5,covered=cv,area=a/Q,err=e/Q,sig=a/e,limit95=(max(a,0)+1.645*e)/Q,expected_if_all_beamlike=ex,limit_share=(max(a,0)+1.645*e)/Q/ex))
    print(tg,'chi2/ndf %.2f'%(c0/(use.sum()-M.shape[1])))
O=pd.DataFrame(O); O.to_csv('res3.csv',index=False,float_format='%.4g'); print(O[O.path_m==19.65].round(3).to_string(index=False))
