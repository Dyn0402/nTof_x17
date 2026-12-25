"""Topology and spectra of the simulated sources at the data's edges (12B response applied to edges): own-arm trigger probability, trackless share, wall tail, >= 2 groups, two-arm share, plastic spectrum."""
from lib import *
R=pd.read_csv('b12_response.csv').set_index(['arm','bar']); f=R.f.unstack().to_numpy(); q=R.c.unstack().to_numpy(); r_=R.r.unstack().to_numpy()
def simE(tag,seed=2):
    """smeared TRUE-scale MeV with the fitted 12B resolution; hardware edges converted to MeV"""
    fs=sorted(glob.glob(f'sim/{tag}_*.parquet')); d=pd.concat([pd.read_parquet(x) for x in fs],ignore_index=True); n=sum(pd.read_parquet(x,columns=['nsim']).nsim.iloc[0] for x in fs); g=np.random.default_rng(seed)
    a=d.arm.map(SIM).to_numpy(); d['arm']=a; lb=np.array([LB[i] for i in range(4)])[a]; pL,pR=d.pL.to_numpy(float),d.pR.to_numpy(float); p=np.stack([np.where(lb==0,pL,pR),np.where(lb==0,pR,pL)],1); p=np.clip(p+g.normal(size=p.shape)*np.maximum(r_[a],.08)*np.sqrt(p*3.455),0,None)
    G=d[['g0','g1','g2','g3']].to_numpy(float); G=np.clip(G+g.normal(size=G.shape)*.11*np.sqrt(G*.47),0,None); ed=(PT[:,None]/K); ed=ed/(f-q*ed); wf=np.array([.95,1.07,.95,1.03]); d['hw']=(G.max(1)>=(WT/W/wf)[a])&(p>=ed[a]).any(1); d['P']=p.max(1); d['bar']=p.argmax(1)+1; d['Wm']=G.max(1); d['ng']=(G>=.3).sum(1); d['e']=d.job.astype('i8')*10**8+d.event; return d,n
if __name__=='__main__':
    e=np.array([3.3,4.1,4.9,5.7,6.5,7.3,8.2,9,10,11,13.4,20])
    for t in('b12m','spl','sls','swl','lib','capm','gtb','gsd'):
        if not glob.glob(f'sim/{t}_*'): continue
        d,n=simE(t); h=d[d.hw]; H=h[(h.P>=3.3)&(h.Wm>=.32)]; y=d[(d.Wm>=.3)&(d.P>=2)]; m=h.merge(y[['e','arm']],on='e',suffixes=('','2')); m=m[m.arm!=m.arm2]; op=((m.arm-m.arm2).abs()==2); N=len(h)
        print(f'{t:5s} per 1e6 primaries {1e6*N/n:9.1f} (N {N}) P>=3.3: {len(H)}  no track {100*(h.ntrk==0).mean():5.1f}%  wall>.76 {100*(H.Wm>.76).mean():5.1f}+-{100*((H.Wm>.76).sum())**.5/max(len(H),1):.1f}%  >1.13 {100*(H.Wm>1.13).mean():5.1f}%  2grp {100*(H.ng>=2).mean():.2f}+-{100*((H.ng>=2).sum())**.5/max(len(H),1):.2f}%  2arm opp {100*op.sum()/N:.2f} adj {100*(~op).sum()/N:.2f}%  spec',(np.histogram(H.P,e)[0]/max(len(H),1)).round(3))
