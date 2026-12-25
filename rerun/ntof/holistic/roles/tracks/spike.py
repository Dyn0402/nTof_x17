import numpy as np,pandas as pd,pyarrow.dataset as ds
from sept26_prelim_analysis import pass1_tracks as P
C=['run','tag','event_id','arm','x_w','y_w','x_tan_theta','y_tan_theta','x_local','y_local','x_n_strips','y_n_strips','x_n_seed','y_n_seed','x_q_sum','y_q_sum','x_q_u90','y_q_u90','x_q_uend','y_q_uend','x_t0','y_t0','chi2dof_x','chi2dof_y','x_n_sig5','y_n_sig5','x_slope_reliable','y_slope_reliable','x_isochronous','y_isochronous','t_since_flash_ns','dca_source_mm','wall_A','wall_C','wall_D','x_rescued','y_rescued','x_dchi2','y_dchi2']
d=P.read(C,arms='ACD',runs=[116,118,149,133,89],filter=ds.field('gated')); cos=set(P.cosmic_tags()); d['tag']=d.tag.astype(str); d['cosmic']=d.tag.isin(cos); d=d[d.cosmic|(d.t_since_flash_ns>25e6)]; d.to_parquet('cache/spike.parquet')
for a in 'ACD':
    for cz in (0,1):
        g=d[(d.arm==a)&(d.cosmic==bool(cz))]; w=g.y_w*1000; h,e=np.histogram(w,np.arange(-3.05,3.1,.1)); print(a,'cosmic' if cz else 'beam',len(g),'y_w um/ns hist centre',h[20:41],'exact zeros x,y',(g.x_w==0).sum(),(g.y_w==0).sum())
        near=(g.y_w.abs()*1000<.3); q=g[near]; o=g[(g.y_w.abs()*1000>2)&(g.y_w.abs()*1000<5)]
        cols=['x_n_strips','y_n_strips','x_n_seed','y_n_seed','x_q_sum','y_q_sum','x_q_u90','y_q_u90','x_q_uend','y_q_uend','x_t0','y_t0','chi2dof_x','chi2dof_y','y_n_sig5','y_dchi2']
        print(pd.DataFrame(dict(near=q[cols].median(),next=o[cols].median())).round(2).T.to_string()); print('  iso y near',q.y_isochronous.mean(),'next',o.y_isochronous.mean(),'rescued',q.y_rescued.mean(),o.y_rescued.mean(),'reliable',q.y_slope_reliable.mean())
