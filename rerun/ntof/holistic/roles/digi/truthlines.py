"""truthlines.py -- straight line (u, v at the mesh, tangents, extent, kinetic energy) of every true electron with >= 20 mm in the gas of the selected events -> lines_{arm}.parquet"""
from dgc import *
for a in 'AC':
    x=pd.read_parquet(O+f'steps_{a}.parquet'); g=x.groupby(['key','trackID'],sort=False); e=g.agg(w0=('w','min'),w1=('w','max'),ke=('ke','max'),q=('edep','sum')); e=e[e.w1-e.w0>=20]; x=x.set_index(['key','trackID']); x=x[x.index.isin(e.index)]; q=x.edep; g=lambda s:s.groupby(level=[0,1],sort=False).sum(); W=g(q); mw=g(q*x.w)/W; vw=g(q*x.w**2)/W-mw**2
    for c in 'uv': m=g(q*x[c])/W; b=(g(q*x[c]*x.w)/W-m*mw)/vw; e['t'+c]=b.reindex(e.index); e[c+'m']=(m+b*(35.1-mw)).reindex(e.index)
    e=e.reset_index(); s=pd.read_parquet(O+f'sel_{a}.parquet').set_index('key').kind; e['kind']=e.key.map(s); e['rank']=e.sort_values('ke',ascending=False).groupby('key').cumcount().reindex(e.index); e.to_parquet(O+f'lines_{a}.parquet',index=False); print(a,len(e),e.groupby(['kind','rank']).size().to_dict())
