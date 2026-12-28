"""parts.py -- factor on Geant4's hydrogen captures and on all other captures, by a fit of the spectrum 1.1-7 MeV at the fixed line scale (own templates of each target); and the ratios in four time windows"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import ll; from ll import mv,smear,nnls2
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); G=pd.read_csv('gains_c.csv').set_index(['per','bar']).H; RUN=dict(none=224345,B4C=224450,**{'3He':224457}); SM=dict(none='jn',B4C='b4h',**{'3He':'w20'}); F=dict(none=.154,B4C=.314,**{'3He':.9}); rng=np.random.default_rng(7); ed=np.array([1.1,1.3,1.5,1.7,1.9,2.1,2.4,2.7,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8]); ZP=np.load('r_224570.npz'); TE,AE=ZP['TE'],ZP['AE']; TW=[1.0079,1.6,3.2,8,20]
L0,L1=np.searchsorted(TE,[32,79]); ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14)
for per,r in RUN.items():
    z=np.load(f'r_{r}.npz'); x=dict(np.load(f'sim_{SM[per]}.npz')); tq=x['t']/1e6; q0=(tq>1.02)&(tq<19.95)&(x['kind']!=3); isH=(x['kind']==1)&(x['Z']==1); D=0; T=[0,0]; W=[0,0]; TT=np.zeros((4,4))
    for b in ll.BARS:
        g=G[per,b]; f=lambda e,g=g:mv(e,g*P.k[b],P.c[b]*g); H=z['H_'+b]/z['Q_'+b[0]]; HP=ZP['H_'+b]/ZP['Q_'+b[0]]; gp=G['prod',b]
        def cnt(E,u,v): 
            i,j=np.searchsorted(TE,[u,v]); y=np.diff(np.interp(f(E),AE,np.r_[0,np.cumsum(H[i:j].sum(0))])); y2=np.diff(np.interp(mv(E,gp*P.k[b],P.c[b]*gp),AE,np.r_[0,np.cumsum(HP[L0:L1].sum(0))])); return y-F[per]*y2*ex(u,v)/ex(TE[L0],TE[L1])
        D=D+cnt(ed,1.0079,19.9); sel=(x['arm']=='DBAC'.index(b[0]))&(x['bar']==int(b[1])-1)
        for k in(0,1):
            m=sel&q0&(isH if k==0 else ~isH)
            for _ in range(3): e=smear(x['e'][m],rng.normal(size=m.sum()),P.a[b],P.b[b]); T[k]=T[k]+np.histogram(e,ed,weights=x['w'][m])[0]/3; W[k]=W[k]+np.histogram(e,ed,weights=x['w'][m]**2)[0]/3
        for n in range(4):
            m=sel&(tq>TW[n])&(tq<TW[n+1])&(x['kind']!=3); e=smear(x['e'][m],rng.normal(size=m.sum()),P.a[b],P.b[b]); w=x['w'][m]
            for c,(lo,hi) in enumerate(((1,1.75),(3,7))): TT[n,2*c]+=cnt(np.array([lo,hi]),TW[n],TW[n+1])[0]; TT[n,2*c+1]+=w[(e>lo)&(e<hi)].sum()
    v=W[0]+W[1]+(.03*D)**2; co,c2=nnls2(D,v,T); I=np.linalg.inv((np.array(T)/v)@np.array(T).T); print(per,'factor H %.2f +- %.2f, other nuclei %.2f +- %.2f, chi2 %.0f / %d'%(co[0],I[0,0]**.5,co[1],I[1,1]**.5,c2,len(D)-2)); print('   data/MC per bin',dict(zip(ed[:-1],(D/(T[0]+T[1])).round(2)))); print('   time',TW,'soft',(TT[:,0]/TT[:,1]).round(2),'hard',(TT[:,2]/TT[:,3]).round(2))
