import numpy as np,pandas as pd,simlib
c=['tag','ev','run','ms','cosmic','x_q_sum','y_q_sum','chi2dof_x','chi2dof_y','x_local','y_local','tanx','tany','y_n_strips','x_n_strips','y_q_u90','x_q_uend','dca_source_mm']
for a in 'ACD':
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=c,filters=[('gated','==',True),('cosmic','==',False),('ms','>=',26),('run','>=',84)]); f=pd.read_parquet(f'cache/far_{a}.parquet',columns=['tag','ev','s','yy']); d=d.merge(f,on=['tag','ev'])
    q=[0,800,1200,1800,2700,4000,7000,1e9]
    try: s=simlib.b12(a,'single') 
    except Exception as x:
        s=None; print('sim',repr(x)[:200])
    for p in 'xy':
        g=d.groupby(pd.cut(d[p+'_q_sum'],q))['chi2dof_'+p].quantile([.16,.5,.84]).unstack().round(2); 
        if s is not None: g['sim50']=s.groupby(pd.cut(s[p+'_q_sum'],q))['chi2dof_'+p].median().round(2)
        print(a,p,'\n',g.to_string())
    # chi2 (charge-normalised) against pointing
    for p in 'xy':
        t=np.log(d['chi2dof_'+p]); t=t-np.interp(np.log(d[p+'_q_sum'].clip(100)),*(lambda b:(b.index.values,b.values))(t.groupby(np.log(d[p+'_q_sum'].clip(100)).round(1)).median())); d['r'+p]=t
    near=d[d.s.abs()<60]; w=lambda z:np.subtract(*np.nanquantile(z,[.84,.16]))/2
    k=pd.qcut(near.rx,8); print(a,'x-pointing width [mm] by chi2x rank',near.groupby(k,observed=True).s.apply(w).round(1).tolist(),'far share',d.groupby(pd.qcut(d.rx,8)).s.apply(lambda z:(z.abs()>60).mean()).round(3).tolist())
    q0=np.nanmedian(d.yy); nz=d[(d.yy-q0).abs()<80]; print(a,'y width by chi2y rank',nz.groupby(pd.qcut(nz.ry,8),observed=True).yy.apply(w).round(1).tolist(),'y far',d.groupby(pd.qcut(d.ry,8)).yy.apply(lambda z:((z-q0).abs()>80).mean()).round(3).tolist())
