"""junk.py -- which simple cut removes B's non-pointing tracks (tuned on the tuning half, quoted on the test half); own-trigger tracks, v > 8."""
import numpy as np,pandas as pd
C=['run','test','ms','v','c','miss','ty','y_local','x_local','coinc_B','wall_B','x_q_sum','y_q_sum','x_t0','y_t0','x_q_u50','y_q_u50','x_n_seed','y_n_seed','x_n_strips','chi2dof_x','chi2dof_y','x_dchi2','y_dchi2','x_tan_err','y_tan_err','ti','gated','x_n_candidates','tx']
b=pd.read_parquet('cache/bc.parquet',columns=C,filters=[('v','>',8),('coinc_B','==',True),('ms','>=',12)]); b['q']=b.x_q_sum+b.y_q_sum; b['bal']=abs(np.log(b.x_q_sum/b.y_q_sum)); b['dt']=abs(b.x_t0+b.x_q_u50-b.y_t0-b.y_q_u50); b['nseed']=np.minimum(b.x_n_seed,b.y_n_seed); b['dc']=np.minimum(b.x_dchi2,b.y_dchi2); b['terr']=b.x_tan_err*42.6/b.v; b['pt']=b.miss.abs()<40; b['far']=b.miss.abs()>60; b['atx']=b.tx.abs()
for nm,m in (('mid',(b.ms<25)),('late',b.ms>=25)):
    g=b[m&~b.test]; print(nm,len(g),'far',g.far.mean().round(3))
    for k,q in (('q',[0,300,600,1000,1500,3000,6000,1e9]),('bal',[0,.1,.2,.4,.7,9]),('dt',[0,50,100,200,300,5000]),('nseed',[0,3,4,5,7,10,99]),('dc',[-1e9,50,150,400,1000,1e9]),('terr',[0,.02,.05,.1,.2,9]),('atx',[0,.2,.4,.6,.8,1,9]),('ti',[-1,0,1,9]),('y_local',[-250,-150,-100,0,100,150,250]),('x_local',[-250,-150,-100,0,100,150,250])):
        z=g.groupby(pd.cut(g[k],q),observed=True).agg(n=('far','size'),far=('far','mean'),pt=('pt','mean')); print('  ',k,[(str(i.right),round(r.n/len(g),3),round(r.far,2)) for i,r in z.iterrows()])
