"""gain.py -- gain of every plastic bar per configuration against production, from the shape of the triggered plastic spectrum (wall cut only), 4-20 ms, free normalisation. Only same-target (3He) comparison is clean -> gain.csv"""
from evts import *; from ntof_calorimetry import scint_cal as S
def load(c): return pd.concat([pd.read_parquet(f'cache/ev_{r}.parquet').assign(run=r) for r in CF[c] if os.path.exists(f'cache/ev_{r}.parquet')])
def Q(c): b=pd.read_csv('cache/bunches.csv'); return b[b.cfg==c].Q.sum()
if __name__=='__main__':
    X=np.geomspace(60,1400,45); L={c:load(c) for c in CF}; rows=[]
    for a in range(4):
        for b in(1,2):
            def h(c,g=1.):
                d=L[c]; d=d[(d.arm==a)&(d.bar==b)&(d.t_us>4e3)&(d.t_us<2e4)&(d.w>=WT[a])]; return np.histogram(d.p*g,X,weights=d.sg)[0],np.histogram(d.p*g,X)[0]
            r,er=h('prod')
            for c in('3Hew','3He2','B4C','Pb'):
                best=(1e99,)
                d=[]
                for g in np.geomspace(.25,2.2,261):   # production spectrum scaled down to this gain
                    d_=L['prod']; 
                    if not d: d=d_[(d_.arm==a)&(d_.bar==b)&(d_.t_us>4e3)&(d_.t_us<2e4)&(d_.w>=WT[a])]; pp,ss=d.p.to_numpy(),d.sg.to_numpy(); d=[1]; y,ey=h(c)
                    lo=max(60,75*g); m=X[:-1]>=lo; r=np.histogram(pp*g,X,weights=ss)[0]; er=np.histogram(pp*g,X)[0]; v0=ey+1; 
                    N=1.
                    for _ in range(3): v=v0+N*N*er; N=(y*r/v)[m].sum()/(r*r/v)[m].sum()
                    chi=((y-N*r)**2/v)[m].sum()+np.log(v)[m].sum()*0; nd=m.sum()-2
                    if chi/nd<best[0]: best=(chi/nd,g,N*Q('prod')/Q(c),nd)
                rows.append(dict(cfg=c,bar=ARM[a]+str(b),g=best[1],norm=best[2],chi2ndf=best[0],ndf=best[3]))
    R=pd.DataFrame(rows); R.to_csv('gain.csv',index=False); print(R.pivot(index='bar',columns='cfg',values=['g','norm','chi2ndf']).round(3).to_string())
