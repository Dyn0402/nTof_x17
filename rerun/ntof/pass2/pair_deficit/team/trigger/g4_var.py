"""Geant4 trigger variants with full arm sums (scint/*.parquet) joined to the track-like leptons (lep20.parquet)."""
import pandas as pd,numpy as np,glob,json
MS,MP=.4751,3.3494; rng=np.random.default_rng(1)
S=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('scint/s*.parquet'))],ignore_index=True); fn=S.fn.unique(); S['e']/=1e6; S['e20']/=1e6
print('files',len(fn))
w=S[S.chan<20].assign(gr=lambda q:q.chan//5); bar=w.groupby(['fn','event','arm']).e.max().rename('bar'); g=w.groupby(['fn','event','arm','gr']).e.sum().unstack('gr',fill_value=0).reindex(columns=range(4),fill_value=0); g.columns=[f'g{i}' for i in range(4)]
p=S[S.chan>=20].groupby(['fn','event','arm','chan']).e.sum().unstack('chan',fill_value=0).reindex(columns=[20,21],fill_value=0); p.columns=['pL','pR']
p20=S[S.chan>=20].groupby(['fn','event','arm','chan']).e20.sum().groupby(['fn','event','arm']).max().rename('p20')
A=pd.concat([bar,g,p,p20],axis=1).fillna(0).reset_index(); A['pm']=A[['pL','pR']].max(axis=1); A['gm']=A[['g0','g1','g2','g3']].max(axis=1)
A.to_parquet('g4_arms.parquet')
L=pd.read_parquet('lep20.parquet'); L=L[L.fn.isin(fn)&(L.tu.abs()<.5)&(L.tv.abs()<.5)]
T=L.groupby(['fn','event','arm']).agg(n=('arm','size'),trig=('trig_arms','first'),plsum=('plas_eV','sum')).reset_index()
def report(lab,ok):
    q=A[ok][['fn','event','arm']].assign(own=True); ev=q[['fn','event']].drop_duplicates().assign(anyt=True)
    e=T.merge(q,how='left',on=['fn','event','arm']).merge(ev,how='left',on=['fn','event']); m=e.anyt.eq(True); o=e.own.eq(True); s=f'{lab:46s} trig={len(ev):6d}'
    for l,mm in (('any',m),('own',o),('A',m&(e.arm==2)),('C',m&(e.arm==3))):
        N=mm.sum();k=(mm&(e.n>=2)).sum(); s+=f' | {l} N={N} r2={k/max(N,1)*100:.2f}+-{np.sqrt(k)/max(N,1)*100:.2f}'
    print(s+f' | trk/trig {m.sum()/max(len(ev),1)/4:.4f}')
if __name__=='__main__':
    report('brief: bar>=.5, plas>=.5 MIP',(A.bar>=.5*MS)&(A.pm>=.5*MP)); report('group sum',(A.gm>=.5*MS)&(A.pm>=.5*MP)); report('20 ns window',(A.gm>=.5*MS)&(A.p20>=.5*MP))
    for x in (.3,.4,.5,.6,.65,.7,.8,.9,1.,1.1,1.2,1.3,1.5): report(f'group .6, plastic {x}',(A.gm>=.6*MS)&(A.pm>=x*MP))
    for x in (.3,.45,.6,.75,1.,1.3): report(f'plastic .8, wall {x}',(A.gm>=x*MS)&(A.pm>=.8*MP))
    c=json.load(open('/media/dylan/data/x17/calorimetry/c1/calib_plastic_e.json'))['bars']; an=json.load(open('/media/dylan/data/x17/calorimetry/wp/summary.json'))['anchor_plas']
    K={k:c[k]['mip_mpv_mv']/an[k] for k in c}; PT=dict(A=112.,C=151.,D=130.)
    # measured response per arm; sim arm 0=D 1=B 2=A 3=C; B has no muon calibration -> D's values
    for scale in (.85,1.,1.15,1.3):
        ok=np.zeros(len(A),bool)
        for i,a in ((0,'D'),(1,'D'),(2,'A'),(3,'C')):
            m=(A.arm==i).to_numpy(); wt={'A':.28,'C':.293,'D':.297}[a]; rw={'A':.12,'C':.16,'D':.18}[a]; sw=A.gm*(1)+rng.normal(size=len(A))*rw*np.sqrt(A.gm*MS)
            pl=[]
            for b,col in ((1,'pL'),(2,'pR')):
                r=c[f'PSS{a}{b}']['resolution_sigma_over_mpv']; pl.append((A[col]+rng.normal(size=len(A))*r*np.sqrt(A[col]*MP))>=scale*PT[a]/K[f'PSS{a}{b}'])
            ok|=m&(sw>=wt).to_numpy()&(pl[0]|pl[1]).to_numpy()
        report(f'measured thr+resolution, plastic edge x{scale}',ok)
