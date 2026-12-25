"""Q4 simulation: summed gas deposit within 8 mm (at entry) of the leading lepton, per path length, for triggered arms (wall_bar >= 0.285, plas_bar >= 3.2 MeV): 12B sample and capture library, and what the heavy tail is made of."""
import pandas as pd,numpy as np,glob
C=['event','arm','track','edep_eV','w_min','w_max','particle','op','u0','v0','px0','py0','pz0','ke0','wall_bar_eV','plas_bar_eV','ov','cap','file']
def go(pat,step,cas=False):
    L=[]
    for f in sorted(glob.glob(pat))[::step]:
        d=pd.read_parquet(f,columns=[c for c in C]); d['k']=d.file.astype(str)+'_'+d.event.astype(str)+'_'+d.arm.astype(str); t=d[(d.wall_bar_eV>=.285e6)&(d.plas_bar_eV>=3.2e6)].k.unique(); d=d[d.k.isin(t)]
        g=d[(d.w_max-d.w_min>25)&d.particle.isin(['e-','e+','mu-'])].copy()
        if not len(g): continue
        n=np.where(g.arm.isin([2,3]),g.pz0,g.px0); p=np.sqrt(g.px0**2+g.py0**2+g.pz0**2); g['c']=abs(n)/p; g=g[g.c>.8]; g=g.sort_values('ke0',ascending=False).drop_duplicates('k')
        m=d.merge(g[['k','track','u0','v0','c','ke0']],on='k',suffixes=('','_l')); m['r']=np.hypot(m.u0-m.u0_l,m.v0-m.v0_l); m['near']=(m.track==m.track_l)|(m.r<8); m['pr']=m.near&(m.track!=m.track_l)&(m.w_max-m.w_min>15)&m.particle.isin(['e-','e+'])
        m['hv']=m.near&~m.particle.isin(['e-','e+','gamma']); m['E']=m.edep_eV*m.near; m['El']=m.edep_eV*(m.track==m.track_l); s=m.groupby('k').agg(E=('E','sum'),El=('El','sum'),c=('c','first'),ke=('ke0_l','first'),pr=('pr','sum'),hv=('hv','sum'),cap=('cap','first')); L.append(s)
    return pd.concat(L)
W='/media/ucla/work/ntof_pass2/g4lib2/'; S={'12B':go(W+'parts_b12/*.parquet',4),'captures':go(W+'parts_lib/*.parquet',1)}; R=np.random.default_rng(0); out=[]
for n,s in S.items():
    x=np.log(s.E*s.c)+R.normal(0,.15,len(s)); x-=np.median(x); s['x']=x; out.append(dict(s=n,n=len(s),**{f'f{k}':(x>np.log(k)).mean() for k in (1.5,2,3,5,10)},two=(s.pr>0).mean(),two_in_f3=(s.pr[x>np.log(3)]>0).mean(),nonlepton=(s.hv>0).mean(),**{f'eff2_f{k}':(x[s.pr>0]>np.log(k)).mean() for k in (1.5,2)}))
    s.to_parquet(f'heavy_{n}.parquet')
print(pd.DataFrame(out).round(5).T); pd.DataFrame(out).to_csv('heavy_sim.csv',index=False); print(S['captures'].groupby('cap').x.agg(['size',lambda x:(x>np.log(3)).mean()]))
