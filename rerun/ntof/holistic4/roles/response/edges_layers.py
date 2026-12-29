"""edges_layers.py -- (1) trigger edges in MeV (electron), old table / spec / tube law, for production; (2) calorimetry closure of AFFECTED.md (late single tracks >= 40 ms, own arm, against Geant4 12B without the sheet): factor on the simulated energy per plastic bar and wall; method of wall_plastic.scale_fit as in spec/walls.py. 'gamma' = k from the gamma lines only, so the plastics are independent of 12B. -> edges_new.csv, layers_new.csv"""
import os; H=os.getcwd()+'/'; import resp as RP,pandas as pd,numpy as np; os.chdir('../spec'); import sys; sys.argv=['x']; from sl import *; from trk import simtr; import rfit as F; M=simtr(); os.chdir(H)
C=pd.read_csv('curves.csv').query("per=='prod'"); SP=pd.read_csv('../spec/edges.csv').set_index('bar'); LE=1.012; O=[]
for b in BARS:
    m=S.ED.edge_mV[b]; e=float(RP.light(m,b))/LE; er=np.interp(e,C[C.bar==b].E,C[C.bar==b].err); g=C[C.bar==b]; sl=np.gradient(np.log(RP.mV(np.array([e*.99,e*1.01])*LE,b)),np.log([e*.99,e*1.01]))[0]; O.append(dict(bar=b,edge_mV=m,edge_MeV_e=e,err=e*er/sl,gamma_dep=e*LE/1.001,gammas_only=float(RP.light(m,b,dk=RP.G.k_gamma[b]/RP.G.k_prod[b]))/LE,old=S.ED.edge_MeV_e[b],spec=SP['2'][b]))
O=pd.DataFrame(O); O.to_csv('edges_new.csv',index=False); print(O.round(3).to_string(index=False))
L=pd.read_parquet('/media/dylan/data/x17/holistic2/escale/lt.parquet'); L=L[(L.ms>=40)&(L.ms<74)&(abs(L.tanx)<.5)&(abs(L.tany)<.5)]; RK=pd.read_csv('../spec/resp_2_K.csv').set_index('bar'); GG=np.linspace(0,40,8001)
def fw(E,b,m):
    if m=='old': r=NEW.loc[b]; return r.k*E*LE/(1+r.c*E*LE)
    if m=='spec': r=RK.loc[b]; return F.f(E*LE,(r.k,r.c,r.L0),'K')
    return RP.mV(E*LE,b,dk=1. if m=='tube' else RP.G.k_gamma[b]/RP.G.k_prod[b])
AB={'old':lambda b:(NEW.a[b],NEW.b[b]),'spec':lambda b:(RK.a[b],RK.b[b]),'tube':RP.ab,'gamma':RP.ab}
def match(d,s,lo,hi):
    md=d[(d>=lo)&(d<hi)].mean(); a,b=.6,1.6
    for _ in range(40): c=.5*(a+b); x=c*s; a,b=(c,b) if x[(x>=lo)&(x<hi)].mean()<md else (a,c)
    return .5*(a+b)
R=[]
for md in AB:
    inv={b:fw(GG,b,md) for bb in ARM for b in(bb+'1',bb+'2')}; rng=np.random.default_rng(2)
    for a in ARM:
        d=L[L.arm==a]; m=M[M.arm==G4[a]]; P=np.tile(m[['pL','pR']].to_numpy(float),(4,1)); W=np.tile(m[['g0','g1','g2','g3']].to_numpy(float),(4,1)); b=[a+'1',a+'2']
        ps=np.stack([np.where(P[:,j]>0,fw(S._pearson(P[:,j]*LE,rng.normal(size=len(P)),*AB[md](b[j]))/LE,b[j],md),0) for j in(0,1)],1); ws=np.stack([S.smear_wall_mV(W[:,j],f'{a}{j+1}',rng) for j in range(4)],1); pd_=d[['p1','p2']].to_numpy(float); wd=d[['s0','s1','s2','s3']].to_numpy(float); lp=1.1*np.array([EDG[x] for x in b]); lw=1.1*EW[a]; kw=np.array([S.W.k[f'{a}{j+1}'] for j in range(4)])
        for j in(0,1):
            ld=(pd_[:,j]/lp[j]>=pd_[:,1-j]/lp[1-j])&(pd_[:,j]>lp[j])&(wd>lw).any(1); ls=(ps[:,j]/lp[j]>=ps[:,1-j]/lp[1-j])&(ps[:,j]>lp[j])&(ws>lw).any(1); I=lambda v:np.interp(v,inv[b[j]],GG); ed,es=I(pd_[ld,j]),I(ps[ls,j]); lo=max(1.15*I(lp[j]),2.5)
            for v,x,y,l,h in(('plastic',ed,es,lo,8.),('wall',(wd/kw)[ld].max(1),(ws/kw)[ls].max(1),.42,1.6)): R.append(dict(resp=md,bar=b[j],var=v,scale=match(x,y,l,h),err=1.3*np.std([match(rng.choice(x,len(x)),rng.choice(y,len(y)),l,h) for _ in range(12)])))
R=pd.DataFrame(R); R.to_csv('layers_new.csv',index=False); print(R.pivot(index='bar',columns=['var','resp'],values='scale').round(3).to_string()); print(R.groupby(['var','resp']).agg(mean=('scale','mean'),rms=('scale','std'),err=('err','mean')).round(3))
