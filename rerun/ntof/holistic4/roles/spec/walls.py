"""walls.py -- energy closure without the rear sheet: late single tracks (>= 40 ms, own arm triggered) against Geant4 12B (no sheet), plastics per bar and SiPM wall per arm and group. Scale = factor on the simulated energy that matches the truncated mean in the window (method of ntof_calorimetry/wall_plastic.scale_fit).
Plastic response: xs's table ('old') or resp_2_K ('K'). Also the wall: scan of the width. -> closure_layers.csv, closure_wallgrp.csv"""
from sl import *; from trk import simtr; import rfit as F; from scipy.stats import ks_2samp
L=pd.read_parquet('/media/dylan/data/x17/holistic2/escale/lt.parquet'); L=L[(L.ms>=40)&(L.ms<74)&(abs(L.tanx)<.5)&(abs(L.tany)<.5)]; M=simtr(); RK=pd.read_csv('resp_2_K.csv').set_index('bar')
def fw(E,b,m): 
    r=(NEW if m=='old' else RK).loc[b]; return r.k*E*S.LE/(1+r.c*E*S.LE) if m=='old' else F.f(E*S.LE,(r.k,r.c,r.L0),'K')
G=np.linspace(0,40,8001); inv=lambda mv,b,m:np.interp(mv,fw(G,b,m),G)
def match(d,s,lo,hi):
    md=d[(d>=lo)&(d<hi)].mean(); a,b=.6,1.6
    for _ in range(40):
        c=.5*(a+b); x=c*s; a,b=(c,b) if x[(x>=lo)&(x<hi)].mean()<md else (a,c)
    return .5*(a+b)
R=[];RG=[]; rng=np.random.default_rng(2)
for md in('old','K'):
    T=(NEW if md=='old' else RK)
    for i,a in enumerate(ARM):
        d=L[L.arm==a]; m=M[M.arm==G4[a]]; P=np.tile(m[['pL','pR']].to_numpy(float),(4,1)); W=np.tile(m[['g0','g1','g2','g3']].to_numpy(float),(4,1)); b=[a+'1',a+'2']
        ps=np.stack([np.where(P[:,j]>0,fw(S._pearson(P[:,j]*S.LE,rng.normal(size=len(P)),T.a[b[j]],T.b[b[j]])/S.LE,b[j],md),0) for j in(0,1)],1); ws=np.stack([S.smear_wall_mV(W[:,j],f'{a}{j+1}',rng) for j in range(4)],1); pd_=d[['p1','p2']].to_numpy(float); wd=d[['s0','s1','s2','s3']].to_numpy(float); lp=1.1*np.array([EDG[x] for x in b]); lw=1.1*EW[a]
        wD=wd/np.array([S.W.k[f'{a}{j+1}'] for j in range(4)]); wS=ws/np.array([S.W.k[f'{a}{j+1}'] for j in range(4)]); 
        for j in(0,1):
            ld=(pd_[:,j]/lp[j]>=pd_[:,1-j]/lp[1-j])&(pd_[:,j]>lp[j])&(wd>lw).any(1); ls=(ps[:,j]/lp[j]>=ps[:,1-j]/lp[1-j])&(ps[:,j]>lp[j])&(ws>lw).any(1); ed,es=inv(pd_[ld,j],b[j],md),inv(ps[ls,j],b[j],md); lo=max(1.15*inv(lp[j],b[j],md),2.5)
            for v,x,y,l,h in(('plastic',ed,es,lo,8.),('wall',wD[ld].max(1),wS[ls].max(1),.42,1.6)):
                s=match(x,y,l,h); e=np.std([match(rng.choice(x,len(x)),rng.choice(y,len(y)),l,h) for _ in range(20)]); xx=x[(x>=l)&(x<h)]; q=lambda c:ks_2samp(xx,(c*y)[(c*y>=l)&(c*y<h)]).statistic; R.append(dict(table=md,arm=a,bar=j+1,var=v,n=len(x),nsim=len(y)//4,scale=s,err=e*1.3,ks1=q(1.),ks=q(s)))
        if md=='K':
            ok=(pd_>lp).any(1)&(wd>lw).any(1); os_=(ps>lp).any(1)&(ws>lw).any(1)
            for g in range(4): x=wD[ok&(wd.argmax(1)==g),g]; y=wS[os_&(ws.argmax(1)==g),g]; x,y=x[x>0],y[y>0]; l=max(.42,1.2*EW[a][g]/S.W.k[f'{a}{g+1}']); s=match(x,y,l,1.6); pk=lambda t:(lambda h,e:e[h.argmax()])(np.convolve(np.histogram(t,np.arange(.2,1.6,.01))[0],np.ones(9),'same'),np.arange(.2,1.6,.01)); RG.append(dict(arm=a,grp=g+1,n=len(x),scale=s,peak_ratio=pk(x)/pk(y),width_table=S.W.a[f'{a}{g+1}'],q90_50_data=np.quantile(x,.9)/np.median(x),q90_50_sim=np.quantile(y,.9)/np.median(y)))
R=pd.DataFrame(R); R.to_csv('closure_layers.csv',index=False); print(R.pivot(index=['arm','bar'],columns=['var','table'],values='scale').round(3).to_string()); print(R.pivot(index=['arm','bar'],columns=['var','table'],values='ks').round(3).to_string()); print(R.groupby('var').err.mean()); RG=pd.DataFrame(RG); RG.to_csv('closure_wallgrp.csv',index=False); print(RG.round(3).to_string())
