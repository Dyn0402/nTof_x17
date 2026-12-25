"""t2.py -- summary per acquisition tag and per run: rates, medians; and 1D/2D maps saved to t2_maps.npz (late >= 25 ms and 12-25 ms, beam)."""
import numpy as np,pandas as pd,pyarrow.parquet as pq
G=pd.read_parquet('cache/trg.parquet',columns=['run','tag','ms','coinc_A','coinc_B','coinc_C','coinc_D','is_flash','bunch'])
G=G[(G.is_flash!=1)&G.ms.notna()]; late=G[G.ms>=25]
den={a:late[late['coinc_'+a].fillna(False).astype(bool)].groupby('tag').size() for a in 'ABCD'}
nb=G.groupby('tag').bunch.nunique(); alln=late.groupby('tag').size()
rows=[]; M={}
C=['run','tag','h','ev','ms','x_local','y_local','tanx','tany','q_total','chi2dof_x','chi2dof_y','x_t0','y_t0','x_q_uend','x_q_u90','y_q_u90','dca_source_mm','x_n_strips','y_n_strips','x_n_dropped','y_n_dropped','v_t']+[f'coinc_{a}' for a in 'ABCD']
ex=np.arange(-200,200.1,5); 
for a in 'ABCD':
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=C,filters=[('gated','==',True),('cosmic','==',False),('ms','>=',12)]); L=d[d.ms>=25]
    own=L[L['coinc_'+a]]; g=L.groupby('tag'); r=g[['run','h','q_total','chi2dof_x','chi2dof_y','x_t0','y_t0','x_q_u90','y_q_u90','x_n_strips','y_n_strips','v_t']].median(); r['n']=g.size(); r['f30']=(L.dca_source_mm<30).groupby(L.tag).mean(); r['own_ev']=own.drop_duplicates(['tag','ev']).groupby('tag').size(); r['den']=den[a]; r['nb']=nb; r['trg']=alln; r['arm']=a; r['dx']=0.
    rows.append(r.reset_index())
    for w,z in (('late',L),('mid',d[d.ms<25])):
        i,j=np.digitize(z.x_local,ex)-1,np.digitize(z.y_local,ex)-1; ok=(i>=0)&(i<80)&(j>=0)&(j<80); z=z[ok]; k=i[ok]*80+j[ok]
        M[f'{a}_{w}_n']=np.bincount(k,minlength=6400).reshape(80,80)
        gb=z.groupby(k)
        for q,s in (('q_total',gb.q_total.median()),('chi2',gb.chi2dof_x.median()),('chi2y',gb.chi2dof_y.median()),('u90',gb.x_q_u90.median()),('dca',gb.dca_source_mm.median()),('ndrop',gb.x_n_dropped.mean()),('nstrip',gb.x_n_strips.median())):
            m=np.full(6400,np.nan); m[s.index]=s.values; M[f'{a}_{w}_{q}']=m.reshape(80,80)
    M[f'{a}_fx']=np.histogram(L.x_local,np.arange(-200,200.01,.1))[0]; M[f'{a}_fy']=np.histogram(L.y_local,np.arange(-200,200.01,.1))[0]
    print(a,len(L),flush=True)
pd.concat(rows).to_parquet('cache/t2_tag.parquet'); np.savez_compressed('cache/t2_maps.npz',**M)
