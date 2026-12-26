"""closure_old.py -- the pose fit of capsule_b12_fit.py (the method of yield's posescan) applied to Geant4 12B tracks whose truth is known.  Tracks: cache/sim_*.parquet, triggered (wall 0.285, plastic 3.2 MeV), smeared with the errors of the digitised tracks (capsule_b12.resid),
same cuts, same share of background as the fit assumes. -> closure_old.csv     usage: closure_old.py   (truth q10 = (10,4.5), q6 = (6,0))"""
import sys,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor as PP
from sept26_prelim_analysis import capsule_b12_fit as F,capsule_b12 as B,capsule_pose as P,capsule_profile as Q
ID={'D':0,'B':1,'A':2,'C':3}
def pseudo(n,a,seed):
    d=pd.read_parquet(f'cache/sim_{n}.parquet',filters=[('arm','==',ID[a])]); d=d[(d.wall_max>=.285)&(d.plas_max>=3.2)&(d.tu.abs()<.6)&(d.tv.abs()<.6)]; r=np.random.default_rng(seed); e=B.resid(a if a in 'AC' else 'A'); i=r.integers(0,len(e),len(d)); g=lambda c,k:d[c].to_numpy()+e[k].to_numpy()[i]
    u,v,tu,tv=g('um','du'),g('vm','dv'),g('tu','dtu'),g('tv','dtv'); k=(abs(tu)<.5)&(abs(tv)<.5)&(abs(u)<P.HALF)&(abs(v)<P.HALF); s=F.FR[a][2]; T=pd.DataFrame(dict(pos=s*(u-Q.FOOT[a]),disp=-s*tu*P.D_PLANE,hgt=v-tv*P.D_PLANE))[k]
    bg=F.pose_data(a)[2].sample(frac=1,random_state=seed+7); nb=int(F.FB[a]/(1-F.FB[a])*len(T)); return pd.concat([T,bg.iloc[:nb]],ignore_index=True)
def job(a):
    n,b=a; F.ZD.clear(); F.ZD.update(ZZ[n]); r=F.fit4((b,F.YC,1)); r['truth']=n; return r
def zz(n): return {a:(F.curve(pseudo(n,a,3)),F.pose_data(a)[2]) for a in 'ACD'}
if __name__=='__main__':
    ZZ={n:zz(n) for n in('q10','q6')}; ZZ['data']={a:F.pose_data(a)[1:] for a in 'ACD'}
    for n in ZZ:
        for a in 'ACD': print(n,a,ZZ[n][a][0].round(2).T.tolist())
    J=[(n,(x,z)) for n in('q10','q6') for x in(2,4,6,8,10,12,14) for z in(-3,0,3,6,9)]
    with PP(2) as p: R=pd.DataFrame(p.map(job,J))
    R.to_csv('closure_old.csv',index=False)
    for n,g in R.groupby('truth'): print(n); print(g.pivot(index='beam_dz',columns='beam_dx',values='chi2').round(1).to_string()); print(g.sort_values('chi2').head(6)[['beam_dx','beam_dz','chi2','chi2_A','chi2_C','chi2_D','x_c','z_c','ax','az']].round(3).to_string())
