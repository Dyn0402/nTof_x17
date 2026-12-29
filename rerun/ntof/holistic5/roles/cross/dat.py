"""dat.py -- pulses of both arms for the A-C lines: E of each plastic bar [MeV, scint_cal period=prod], wall mV, by entry and exit arm (wall time). Rings 20-200 mm only, open > 129.1. -> cache/dat.parquet, cache/cos.parquet (beam-off two-wall pairs, no tracks)"""
import sys,os,glob; P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; HERE=os.getcwd(); sys.path.insert(0,P2); os.makedirs('cache',exist_ok=True); os.chdir(P2)
from lib import *; import scint_cal_snap as SC
D=load(); D=D[(D.pair=='AC')&(D.w>=0)&(D.vax>=20)&(D.vax<200)&(D.open>129.1)&(D.inn|D.off)]; D=D[~D.inn|~D.duplicated(['run','sub','pid','inn'])].reset_index(drop=True); O=[]
for (r,s),g in D.groupby(['run','sub']):
    h=pd.read_parquet(f'cache/hits/run_{r}_{s}.parquet') if os.path.exists(f'cache/hits/run_{r}_{s}.parquet') else None
    h=h[h.det>=4]; g=g.reset_index()
    for i in '12':
        a=g[['index','event_id','arm'+i,'y'+i]].rename(columns={'arm'+i:'arm','y'+i:'yy'}); q=a.merge(h.assign(arm=(h.det-4).map(dict(enumerate('ABCD')))),on=['event_id','arm']); q=q[(q.y-q.yy).abs()<10]; q=q.groupby(['index','arm','dn']).mv.max().reset_index(); q['side']=i; O.append(q)
O=pd.concat(O); O['E']=0.
for (a,b),i in O.groupby(['arm','dn']).groups.items(): pass
O=O.reset_index(drop=True)
for (a,b),i in O.groupby(['arm','dn']).groups.items(): O.loc[i,'E']=SC.plastic_MeV(O.mv[i].to_numpy(),f'{a}{b}',period='prod')[0]; O.loc[i,'over']=O.mv[i]>SC.edge(f'{a}{b}')
m=O.sort_values('E',ascending=False).drop_duplicates(['index','side']); t=O.groupby(['index','side'])[['E','over']].agg(dict(E='sum',over='max'))
for i in '12':
    x=m[m.side==i].set_index('index'); D['pE'+i]=x.E.reindex(D.index).fillna(0); D['pB'+i]=x.dn.reindex(D.index).fillna(0); z=t.xs(i,level='side'); D['pS'+i]=z.E.reindex(D.index).fillna(0); D['ov'+i]=z.over.astype(float).reindex(D.index).fillna(0)
first=np.where(D['T']<0,'A','C'); D['ent']=np.where(D.arm1==first,'1','2')
for c in ('pE','pB','pS','ov','mv','q_rel','arm'):
    D[c+'_in']=np.where(D.ent=='1',D[c+'1'],D[c+'2']); D[c+'_out']=np.where(D.ent=='1',D[c+'2'],D[c+'1'])
D['trig_in']=D.ent=='1'; os.chdir(HERE); D.to_parquet('cache/dat.parquet'); print(len(D),D[D.inn].groupby('w')[['trig_in','ov_in','ov_out','pE_in','pE_out','mv_in','mv_out']].mean())
