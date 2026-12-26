import numpy as np,pandas as pd,sys
import s1,live_cm
from ntof_tracking import wft_beam as wb
from wft import io as wio
from rerun.ntof.ringing import deflect
tag='260805_14H06_000'; cfg=s1.cfgof('run_145','stat090_0000'); pm=wio.strip_position_map(cfg)
t=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_D.parquet',filters=[('tag','==',tag),('gated','==',True),('ms','>',30),('wall_D','==',True)]).set_index('ev')
ev=[520,791,943,1667,2900,3051,3511,4194]
H=wb.read_hits_tag(wb.hits_file_for_tag(cfg,tag),(1,2)); H=H[H.eventId.isin(ev)]
f=[x for x in wio.subrun_files(cfg.BASE_PATH,cfg.RUN,cfg.SUB_RUN,1) if wio.file_tag(x)==tag][0]
old={e:W for e,_,W in wio.FeuReader(f).iter_events(set(ev))}; no=wio.FeuReader(f).noise; live_cm.install(); r=wio.FeuReader(f); new={e:W for e,_,W in r.iter_events(set(ev))}
C=pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage2/run_145/stat090_0000/D/run_145_stat090_0000_{tag}_D.candidates.parquet')
for e in ev:
    c=C[(C.event_id==e)&(C.plane=='x')].sort_values('rank').iloc[0]; k=np.flatnonzero(np.abs(pm[1]-c.p0)<abs(c.tan_theta)*28+3); k=k[np.argsort(pm[1][k])]; h=H[(H.eventId==e)&(H.feu==1)].set_index('channel')
    print('\nev',e,'p0 %.1f tan %.2f q %.0f n %d chi2dof %.1f'%(c.p0,c.tan_theta,c.q_sum,c.n_strips,c.chi2/c.dof),'sep to source',t.loc[[e]].dca_source_mm.round(0).tolist(),'nblocked',r.blocked[e].sum())
    print(' ch',k.tolist()); print(' hit sig',[round(float(h.significance.get(i,0)),1) for i in k]); print(' old pk',old[e][k].max(1).round().astype(int).tolist()); print(' new pk',new[e][k].max(1).round().astype(int).tolist()); print(' new nz',r.noise[k].round().astype(int).tolist(),' old nz',no[k].round().astype(int).tolist()); print(' beta',r.ref.beta[k].round(1).tolist(),'never',r.ref.never[k].astype(int).tolist(),'dead',[int(i in s1.cal.dead['x']) for i in k])
