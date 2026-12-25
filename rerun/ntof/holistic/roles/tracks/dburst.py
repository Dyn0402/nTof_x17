import numpy as np,pandas as pd,matplotlib.pyplot as plt
c=['run','tag','ev','bunch','ms','x_local','y_local','q_total','x_n_strips','y_n_strips','x_q_uend','y_q_uend','x_t0','y_t0','chi2dof_x','chi2dof_y','wall_D','coinc_D','tanx','tany','dca_source_mm','x_cens_frac','x_n_flagged','amp_norm','x_n_sig5','y_n_sig5','xy_balance_ok']
d=pd.read_parquet('cache/trk_D.parquet',columns=c,filters=[('gated','==',True),('cosmic','==',False),('ms','>=',0.5)]).sort_values(['tag','ev'])
e=np.arange(0,40,1.); h=np.histogram(d.ms,e)[0]; hw=np.histogram(d.ms[d.wall_D],e)[0]; print('gated D tracks per ms',h.tolist()); print('wall fraction',(hw/h).round(2).tolist())
j=d[(d.ms>=14)&(d.ms<24)&~d.wall_D]; g=d[(d.ms>=26)&d.wall_D]
cols=['x_local','y_local','tanx','tany','q_total','x_n_strips','y_n_strips','x_q_uend','y_q_uend','x_t0','y_t0','chi2dof_x','chi2dof_y','x_cens_frac','x_n_flagged','amp_norm','x_n_sig5','y_n_sig5']
print(pd.DataFrame({f'junk{q}':j[cols].quantile(q) for q in(.16,.5,.84)}|{f'good{q}':g[cols].quantile(q) for q in (.16,.5,.84)}).round(2).to_string())
H,x,y=np.histogram2d(j.x_local,j.y_local,[np.arange(-200,201,10)]*2); k=np.argsort(H.ravel())[::-1][:12]; print('hottest 10 mm cells',[(int(x[i//40]),int(y[i%40]),int(H.ravel()[i])) for i in k],'share',(H.ravel()[k].sum()/len(j)).round(3))
print('per run junk per bunch',(j.groupby('run').size()/d.groupby('run').apply(lambda z:z.drop_duplicates(['tag','bunch']).shape[0],include_groups=False)).round(2).to_dict())
# burst event numbers: junk per bunch distribution
n=j.groupby(['tag','bunch']).size(); print('bunches with junk',len(n),'junk per such bunch',n.describe().round(1).to_dict())
print('ringing period: dt of consecutive same bunch'); 
f,ax=plt.subplots(1,3,figsize=(14,4)); ax[0].step(e[:-1],h,where='post',label='all gated D'); ax[0].step(e[:-1],hw,where='post',label='with the wall of D'); ax[0].set_yscale('log'); ax[0].legend(); ax[0].set_xlabel('ms since flash'); ax[1].hist2d(j.x_local,j.y_local,bins=80,cmin=1); ax[1].set_xlabel('x_local'); ax[1].set_ylabel('y_local'); ax[1].set_title('no wall, 14-24 ms'); ax[2].hist2d(j.ms,j.x_local,bins=[100,100],cmin=1); ax[2].set_xlabel('ms'); ax[2].set_ylabel('x_local'); f.tight_layout(); f.savefig('fig_D_junk.png',dpi=80)
