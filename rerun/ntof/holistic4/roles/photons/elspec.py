"""elspec.py -- data and Geant4 plastic spectra 1-10 MeV (0.25 MeV bins), 1.008-19.95 ms, sum of 8 bars, per 7e12 p, with the tube law of role response; variants of the gain. Run in ../response with its env. -> elspec.npz"""
import os,sys; OUT='/media/ucla/work/ntof_pass2/holistic4/photons/'; src=open('early2.py').read(); src=src[:src.index('MS={n:')].replace("H=os.getcwd()+'/'","H='/media/ucla/work/ntof_pass2/holistic4/response/'"); exec(src); EB=np.arange(1,10.01,.25); nE=len(EB)-1
def dspec(per,m,TT):
    T=TT; ZP=np.load(H3+'ref3/room2/r_224570.npz'); u,v=np.searchsorted(ZP['TE'],[L0,L1]); Q=np.zeros(8); N=np.zeros((8,len(T)-1,nE)); out=np.zeros((8,len(T)-1,nE)); Vv=out.copy()
    for r in RUN[per]:
        z=np.load(H3+f'ref3/room2/r_{r}.npz'); TE,AE=z['TE'],z['AE']
        for i,b in enumerate(BARS): C=np.vstack([np.zeros(400),np.cumsum(z['H_'+b],0)]); h=np.diff(np.array([np.interp(np.log(T),np.log(TE),C[:,k]) for k in range(400)]).T,axis=0); e=m(EB,b,per); N[i]+=[np.diff(np.interp(e,AE,np.r_[0,np.cumsum(k)])) for k in h]; Q[i]+=float(z['Q_'+b[0]])
    for i,b in enumerate(BARS): l=np.diff(np.interp(m(EB,b,'prod'),ZP['AE'],np.r_[0,np.cumsum(ZP['H_'+b][u:v].sum(0))]))/float(ZP['Q_'+b[0]]); s=F[per]*np.array([ex(a,c) for a,c in zip(T[:-1],T[1:])])[:,None]*l/ex(ZP['TE'][u],ZP['TE'][v]); out[i]=N[i]/Q[i]-s; Vv[i]=(N[i]+.5)/Q[i]**2+(.03*s)**2
    return out,Vv
def mspec(x,sel,nrep=6):
    r=np.random.default_rng(2); O=np.zeros((2,8,nE))
    for i,b in enumerate(BARS):
        q=np.flatnonzero(sel&(x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)&(x['ms']>1.0079)&(x['ms']<19.95)); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.)
        for _ in range(nrep): s=smear(e,r.normal(size=len(e)),*RP.ab(b)); O[0,i]+=np.histogram(s,EB,weights=w)[0]/nrep; O[1,i]+=np.histogram(s,EB,weights=w**2)[0]/nrep
    return O
D={}; TT=np.array([1.0079,5.,19.95])
for per in('none','B4C','3He'):
    for nm,m in(('0',mnew()),('p',mnew(1.02)),('m',mnew(.98))): D[f'D_{per}_{nm}'],D[f'V_{per}_{nm}']=dspec(per,m,TT)
    x=X[per]; h=(x['kind']==1)&(x['Z']==1); D[f'H_{per}']=mspec(x,h); D[f'N_{per}']=mspec(x,~h); D[f'E_{per}']=mspec(X['E_3He' if per=='3He' else 'E_none'],np.ones(len(X['E_3He' if per=='3He' else 'E_none']['ms']),bool))
    for z in(5,6,7,11,13,14,19,20,24,25,26,28,29): D[f'Z{z}_{per}']=mspec(x,(x['kind']==1)&(x['Z']==z))
    u=EB[:-1]>=3; k=u&(EB[:-1]<7); a=EB[:-1]>=7; a&=EB[:-1]<9; g=(D[f'H_{per}']+D[f'N_{per}']+D[f'E_{per}'])[0].sum(0); d=D[f'D_{per}_0'].sum((0,1)); print(per,'hard %.0f / %.0f = %.2f; 7-9 %.2f; soft %.2f'%(d[k].sum(),g[k].sum(),d[k].sum()/g[k].sum(),d[a].sum()/g[a].sum(),d[:3].sum()/g[:3].sum()))
D['EB']=EB; D['ab']=np.array([RP.ab(b) for b in BARS]); np.savez(OUT+'elspec.npz',**D)
