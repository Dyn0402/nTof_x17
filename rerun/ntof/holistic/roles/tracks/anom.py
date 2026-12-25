"""anom.py -- isolation forest on track shape features (A and C, gated, one arm at a time), trained on runs with run//2 even, applied to both halves; the 1 % most isolated tracks grouped with k-means; the share of each class in the two halves, beam late / mid / beam-off, and what it looks like."""
import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from miniml import *
F=['lqx','lqy','lxy','nx','ny','sx','sy','ux','uy','rx','ry','ex','ey','tx','ty','cx','cy','fx','fy','cand']
def feat(d):
    X=pd.DataFrame(index=d.index); X['lqx']=np.log(d.x_q_sum.clip(50)); X['lqy']=np.log(d.y_q_sum.clip(50)); X['lxy']=X.lqx-X.lqy; X['nx']=d.x_n_strips-28*d.tanx.abs(); X['ny']=d.y_n_strips-28*d.tany.abs(); X['sx']=d.x_n_seed; X['sy']=d.y_n_seed; X['ux']=d.x_q_u50; X['uy']=d.y_q_u50; X['rx']=d.x_q_u90; X['ry']=d.y_q_u90; X['ex']=d.x_q_uend; X['ey']=d.y_q_uend; X['tx']=d.x_t0; X['ty']=d.y_t0; X['cx']=np.log(d.chi2dof_x.clip(.1)); X['cy']=np.log(d.chi2dof_y.clip(.1)); X['fx']=d.x_n_dropped.clip(0,60); X['fy']=d.y_n_dropped.clip(0,60); X['cand']=d.n_cand_x+d.n_cand_y
    return X.fillna(0)
C=['run','tag','ev','ms','cosmic','x_local','y_local','tanx','tany','q_total','x_q_sum','y_q_sum','x_n_strips','y_n_strips','x_n_seed','y_n_seed','x_q_u50','y_q_u50','x_q_u90','y_q_u90','x_q_uend','y_q_uend','x_t0','y_t0','chi2dof_x','chi2dof_y','x_n_dropped','y_n_dropped','n_cand_x','n_cand_y','dca_source_mm','track_id']
import sys
for a in 'AC':
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=C+['wall_'+a],filters=[('gated','==',True),('run','>=',84)]); d=d[d.cosmic|(d.ms>=12)].reset_index(drop=True); d['half']=(d.run//2)%2
    late=(~d.cosmic)&(d.ms>=25); tr=d[late&(d.half==0)].sample(150000,random_state=0); sc=StandardScaler().fit(feat(tr)); Xt=sc.transform(feat(tr)).clip(-8,8); I=IsolationForest(150,max_samples=2048,n_jobs=2,random_state=0).fit(Xt)
    s=pd.concat([d[late].sample(400000,random_state=1),d[(~d.cosmic)&(d.ms<25)].sample(200000,random_state=1),d[d.cosmic].sample(80000,random_state=1)]).copy(); X=sc.transform(feat(s)).clip(-8,8); s['score']=I.score_samples(X); cut=np.quantile(s.score[(s.half==0)&~s.cosmic&(s.ms>=25)],.01); an=s.score<cut
    K=KMeans(8,n_init=5,random_state=0).fit(X[(an&(s.half==0)&~s.cosmic&(s.ms>=25)).to_numpy()]); s['cl']=-1; s.loc[an,'cl']=K.predict(X[an.to_numpy()])
    S={'late even':(~s.cosmic)&(s.ms>=25)&(s.half==0),'late odd':(~s.cosmic)&(s.ms>=25)&(s.half==1),'mid':(~s.cosmic)&(s.ms<25),'off':s.cosmic}; print('=====',a,{k:int(v.sum()) for k,v in S.items()}); rows=[]
    for c in range(-1,8):
        z=s[(s.cl==c)&S['late even']|((s.cl==c)&S['late odd'])]; rows.append(dict(cl=c,**{k+' %':100*(s.cl[v]==c).mean() for k,v in S.items()},wall=z['wall_'+a].mean(),dca=z.dca_source_mm.median(),**{q:z[q].median() for q in ('x_q_sum','y_q_sum','x_n_strips','y_n_strips','x_n_seed','y_n_seed','x_q_u50','x_q_u90','y_q_u90','x_t0','y_t0','chi2dof_x','chi2dof_y','x_n_dropped','y_n_dropped','n_cand_x','x_local','y_local')},absx=z.x_local.abs().median()))
    print(pd.DataFrame(rows).round(3).T.to_string()); s[s.cl>=0].to_parquet(f'cache/anom_{a}.parquet')
