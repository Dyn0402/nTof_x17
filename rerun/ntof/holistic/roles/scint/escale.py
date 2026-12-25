"""mV/MeV of every plastic bar and wall group from 12B electrons (40-76 ms, emulated triggers from the full trees, no DREAM), against the 12B simulation at the measured capsule position (calo/sim/b12m).
Shape fit above 1.15 x the trigger edge, free normalisation, scale and resolution; cosmics subtracted with run_149 beam-off bunches. -> escale.csv, spectra in escale_spec.npz"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob,sys,os
from scipy.optimize import minimize

ED=pd.read_csv('edges.csv'); EP={(r.arm,r.ch):r.T_eq for r in ED[ED.kind=='plastic'].itertuples()}; EW={(r.arm,r.ch):r.T_eq for r in ED[ED.kind=='wall'].itertuples()}
KP={'A1':38.55,'A2':42.87,'C1':71.22,'C2':68.25,'D1':45.64,'D2':58.01,'B1':50.,'B2':50.}; KW=dict(A=92.77,B=120.,C=129.62,D=124.64); SA={3:0,1:1,0:2,2:3}   # data arm index of sim arm: 0->D 1->B 2->A 3->C
SA={0:3,1:1,2:0,3:2}; T0,T1=float(os.environ.get('T0',40)),float(os.environ.get('T1',74))
S=pd.concat([pd.read_parquet(f) for f in glob.glob('../calo/sim/b12m*.parquet')]); S['A']=S.arm.map(SA)
D=[];nb=0
for f in sorted(glob.glob('cand2/*.parquet')):
    c=pd.read_parquet(f,columns=['s0','s1','s2','s3','p1','p2','arm','t','bunch','run']); nb+=c.bunch.nunique(); c=c[(c.t>T0)&(c.t<T1)]; D.append(c[(c[['s0','s1','s2','s3']].max(axis=1)>25)&(c[['p1','p2']].max(axis=1)>110)])
D=pd.concat(D); 
from offl import off
O,expo=off(); fo=nb*(T1-T0)/expo; print('beam bunches',nb,'cosmic pairs',len(O),'scale',fo)
rng=np.random.default_rng(3); R=[];SP={}
def fitk(x,o,E,k0,mip,lo,hi,r0):
    b=np.linspace(lo,hi,41); h=np.histogram(x,b)[0].astype(float); ho=np.histogram(o,b)[0]*fo if o is not None else 0*h; y=h-ho; v=h+ho*fo+1; z=rng.normal(size=(8,len(E))); 
    def mod(p):
        e=(E+z*abs(p[1])*np.sqrt(np.maximum(E,0)*mip)).ravel()*p[0]*k0; m=np.histogram(e,b)[0]/8.; vm=m/8.+m; a=(y*m/v).sum()/(m*m/v).sum(); return a,m
    def c2(p):
        if p[0]<.5 or p[0]>1.8 or abs(p[1])>.5: return 1e9
        a,m=mod(p); return ((y-a*m)**2/(v+a*a*m)).sum()+((p[1]-r0)/.05)**2
    best=min((minimize(c2,[s,r0],method='Nelder-Mead',options=dict(xatol=1e-3,fatol=.05)) for s in(.85,.95,1.05,1.2)),key=lambda r:r.fun); p=best.x
    g=np.arange(-.08,.081,.005); L=np.array([min(c2([p[0]+u,q]) for q in np.linspace(p[1]-.05,p[1]+.05,7)) for u in g]); L-=min(L.min(),best.fun); ok=g[L<max(1,best.fun/38)]; a,m=mod(p); return p[0],max((ok.max()-ok.min())/2,.0025) if len(ok) else np.nan,abs(p[1]),best.fun,len(x),ho.sum()/max(h.sum(),1),b,y,np.sqrt(v),a*m
for ai,a in enumerate('ABCD'):
    d=D[D.arm==ai]; W=d[['s0','s1','s2','s3']].to_numpy(); ew=np.array([EW[a,g] for g in(1,2,3,4)]); k=(W>1.15*ew).any(1); d=d[k]; W=W[k]; s=S[S.A==ai]; G=s[['g0','g1','g2','g3']].to_numpy(); kg=(G.max(1)>1.15*ew.max()/KW[a]); s=s[kg]; G=G[kg]; q=O[O['a']==ai] if O is not None else None
    for bar in (1,2):
        p,po=d[f'p{bar}'].to_numpy(),d[f'p{3-bar}'].to_numpy(); m=p/KP[f'{a}{bar}']>po/KP[f'{a}{3-bar}']; lo=1.15*EP[a,bar]; k0=KP[f'{a}{bar}']; hi=max(7.*k0,lo*2)
        for lab,(e1,e2) in dict(L=('pL','pR'),R=('pR','pL')).items():
            e=s.loc[s[e1]>s[e2],e1].to_numpy(); r=fitk(p[m],q['p'][q['bar']==bar] if q is not None else None,e,k0,3.4,lo,hi,.15); SP[f'{a}{bar}{lab}']=np.array([r[6][:-1],r[7],r[8],r[9]]); R.append(dict(ch=f'P{a}{bar}',sim=lab,scale=r[0],err=r[1],res=r[2],chi2=r[3],ndf=38,n=r[4],cosmic=r[5],k_mu=k0,k_12B=k0*r[0],edge_mV=EP[a,bar],edge_MeV_mu=EP[a,bar]/k0,edge_MeV_12B=EP[a,bar]/k0/r[0]))
    pm=np.maximum(d.p1/EP[a,1],d.p2/EP[a,2]).to_numpy()>1.1
    for g in range(4):
        m=pm&(W.argmax(1)==g); e=G[(G.argmax(1)==g)&(s[['pL','pR']].max(axis=1)>2.8).to_numpy(),g]; r=fitk(W[m,g],q['w'][q['g']==g] if q is not None else None,e,KW[a],.462,1.15*ew[g],3.*.47*KW[a],.12); SP[f'{a}g{g+1}']=np.array([r[6][:-1],r[7],r[8],r[9]])
        R.append(dict(ch=f'W{a}{g+1}',sim='',scale=r[0],err=r[1],res=r[2],chi2=r[3],ndf=38,n=r[4],cosmic=r[5],k_mu=KW[a],k_12B=KW[a]*r[0],edge_mV=ew[g],edge_MeV_mu=ew[g]/KW[a],edge_MeV_12B=ew[g]/KW[a]/r[0]))
R=pd.DataFrame(R); R.to_csv(f'escale_{T0:.0f}_{T1:.0f}.csv',index=False); np.savez(f'escale_spec_{T0:.0f}.npz',**SP); print(R.round(3).to_string())
