"""dep.py -- kept pairs per 1e5 tracked events against run block, gain, drift speed, plastic amplitude, wall amplitude, first-track slope; chi2 of a constant (randoms not subtracted: they follow the rate)"""
from lib2 import *; from scipy.stats import chi2
c=['arm','ms','trig_this_arm','tag','event_id','nrun','v_t','ln_gain','plastic_mv_this_arm','wall_mv_this_arm']; b=pd.read_parquet(S+'trk_beam.parquet'); c=[x for x in c if x in b]; b=b[b.trig_this_arm.fillna(False).astype(bool)][c]; D=pd.read_parquet(S+'pairs_beam.parquet'); D=D[D.kept]; Q=pd.read_csv(S+'norm.csv'); out=[]
for a in 'AC':
    e=b[b.arm==a].drop_duplicates(['tag','event_id']).set_index(['tag','event_id']); d=D[D.arm==a].set_index(['tag','event_id']); e['two']=e.index.isin(d.index)
    for v in ('nrun','v_t','ln_gain','plastic_mv_this_arm','wall_mv_this_arm'):
        if v not in e: print('no',v); continue
        x=e[v].astype(float); q=np.unique(x.quantile(np.linspace(0,1,8))); g=e.groupby(pd.cut(x,q,include_lowest=True),observed=True).two.agg(['sum','size']); r=1e5*g['sum']/g['size']; s=1e5*np.sqrt(g['sum'])/g['size']; m=1e5*g['sum'].sum()/g['size'].sum(); X=((r-m)**2/s**2).sum(); print(a,v,[f'{i.left:.4g}' for i in g.index],r.round(0).tolist(),'+-',s.round(0).tolist(),'chi2 %.1f / %d p %.3f'%(X,len(g)-1,chi2.sf(X,len(g)-1)))
