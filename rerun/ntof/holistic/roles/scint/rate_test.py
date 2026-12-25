"""Closure of the energy scale by COUNTS: 12B triggers per bar (40-74 ms, emulated from the full trees, cosmics subtracted) with E > Ecut (same MeV cut everywhere, above every edge) over the 12B simulation.
Bar 1 = sim L (u < 0), bar 2 = sim R on every arm (pinned by the wall groups in front). Must be one constant for all bars if the scales are right (arms are equal by construction). -> rate_test.csv"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob
from offl import off
Rr=pd.read_csv('escale_40_74.csv'); r=Rr[Rr.ch.str[0]=='P']; r=r[((r.ch.str[2]=='1')&(r.sim=='L'))|((r.ch.str[2]=='2')&(r.sim=='R'))].set_index('ch'); w=Rr[Rr.ch.str[0]=='W'].set_index('ch')
S=pd.concat([pd.read_parquet(f) for f in glob.glob('../calo/sim/b12m*.parquet')]); S['A']=S.arm.map({0:3,1:1,2:0,3:2}); D=[];nb=0;PR=0
for f in sorted(glob.glob('cand2/*.parquet')):
    c=pd.read_parquet(f,columns=['s0','s1','s2','s3','p1','p2','arm','t','bunch','ppp']); nb+=c.bunch.nunique(); PR+=c.groupby('bunch').ppp.first().sum()*1e10; c=c[(c.t>40)&(c.t<74)]; D.append(c[(c[['s0','s1','s2','s3']].max(axis=1)>25)&(c[['p1','p2']].max(axis=1)>110)])
D=pd.concat(D); O,expo=off(); fo=nb*34/expo; rng=np.random.default_rng(1); out=[]; print('bunches',nb,'protons %.3g'%PR)
for ai,a in enumerate('ABCD'):
    s=S[S.A==ai]; G=s[['g0','g1','g2','g3']].to_numpy(); d=D[D.arm==ai]; o=O[O['a']==ai]; ng=3 if a=='D' else 4; kw=np.array([w.k_12B[f'W{a}{g+1}'] for g in range(ng)]); W=(d[[f's{g}' for g in range(ng)]].to_numpy()/kw).max(1)>.45; Wo=(np.stack([o[f's{g}'] for g in range(ng)],1)/kw).max(1)>.45
    for bar,e1,e2 in((1,'pL','pR'),(2,'pR','pL')):
        n=f'P{a}{bar}'
        for lab,k in(('12B',r.k_12B[n]),('muon',r.k_mu[n])):
            for ec in(3.3,4.0,5.0):
                x=((d[f'p{bar}']>ec*k)&(d[f'p{bar}']>d[f'p{3-bar}'])&W).sum(); c=((o['bar']==bar)&(o['p']>ec*k)&Wo).sum(); e=s[e1].to_numpy(); e=e+rng.normal(size=len(e))*r.res[n]*np.sqrt(np.maximum(e,0)*3.4); g=G[:,:ng]+rng.normal(size=(len(G),ng))*.1*np.sqrt(G[:,:ng]*.462); m=((e>ec)&(s[e1]>s[e2])&(g.max(1)>.45)).sum()
                out.append(dict(bar=n,scale=lab,ecut=ec,data=x,cosmic=c*fo,sim=m,ratio=(x-c*fo)/m,err=np.sqrt(x+c*fo**2+(x-c*fo)**2/m)/m))
T=pd.DataFrame(out); T.to_csv('rate_test.csv',index=False); print(T.pivot(index='bar',columns=['scale','ecut'],values='ratio').round(3).to_string()); print(T.err.max())
for (l,e),q in T[~T.bar.str.contains('B')|(T.scale=='12B')].groupby(['scale','ecut']): print(l,e,'mean',q.ratio.mean().round(4),'rms/mean',(q.ratio.std()/q.ratio.mean()).round(4), 'without B',(q.ratio[~q.bar.str.contains('B')].std()/q.ratio[~q.bar.str.contains('B')].mean()).round(4))
