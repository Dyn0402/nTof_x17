"""ev2.py -- the judgement table from ev_tracks.parquet: false share, wall-confirmed, D/A, repeat rate, late loss; even / odd acquisitions"""
import numpy as np,pandas as pd,sys
E=[1,3,5,8,12,16,18,20,22,24,26,30,40,76]
T=pd.read_parquet('ev_tracks.parquet'); T['odd']=T.tag.str[-3:].astype(int)%2==1; tags=sorted(T.tag.unique()); print(len(tags),'acquisitions'); SUB=None
if len(sys.argv)>1:
    q=pd.read_parquet(sys.argv[1]); SUB=set(zip(q.tag,q.eventId))
def cut(d,c): return d if SUB is None else d[[k in SUB for k in zip(d.tag,d[c])]]
A=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_A.parquet',columns=['tag','ev','ms','gated','dca_source_mm','wall_A'],filters=[('gated','==',True),('tag','in',tags)])
G=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trg.parquet',columns=['tag','eventId','ms','is_flash','coinc_D','coinc_A'],filters=[('tag','in',tags)]); G=G[G.is_flash!=1]; G=cut(G,'eventId'); A=cut(A,'ev')
D0=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_D.parquet',columns=['tag','ev','ms','gated','dca_source_mm','wall_D','x_local','y_local','coinc_D'],filters=[('gated','==',True),('tag','in',tags)]); D0=cut(D0,'ev')
F={'pass2 (reco gate)':T[(T['mode']=='pass2')],'pass2 tables (with d_faint)':D0.rename(columns=dict(ev='event_id',dca_source_mm='dca',wall_D='wall')),'live (reco gate)':T[T['mode']=='live'],'live (amp > .25)':T[(T['mode']=='live')&(T.ampn>=.25)]}
def rep(d):
    d=d.sort_values(['tag','event_id']); x,y,t,e=d.x_local.to_numpy(),d.y_local.to_numpy(),d.ms.to_numpy(),d.event_id.to_numpy(); tg=d.tag.to_numpy(); n=k=0
    for s in range(1,8):
        m=(tg[s:]==tg[:-s])&(e[s:]!=e[:-s])&(np.abs(t[s:]-t[:-s])<.3)&(np.abs(e[s:]-e[:-s])<4); n+=m.sum(); k+=(m&(abs(x[s:]-x[:-s])<4)&(abs(y[s:]-y[:-s])<4)).sum()
    return k/max(n,1),n
rows=[]
for sel,q in (('all',None),('odd',True)):
  tg=[t for t in tags if q is None or (int(t[-3:])%2==1)==q]
  for n,d in F.items():
    d=d[d.tag.isin(tg)]
    for lo,hi in zip(E[:-1],E[1:]):
        s=d[(d.ms>=lo)&(d.ms<hi)]; a=A[(A.ms>=lo)&(A.ms<hi)&A.tag.isin(tg)]; ap=(a.wall_A&(a.dca_source_mm<40)).sum(); g=G[(G.ms>=lo)&(G.ms<hi)&G.tag.isin(tg)]
        sw=s[s.wall]; pw=(sw.dca<40).sum(); r,nr=rep(s); one=s[s.coinc].drop_duplicates(['tag','event_id']) if 'coinc' in s else s[s.coinc_D].drop_duplicates(['tag','event_id'])
        rows.append(dict(sel=sel,table=n,lo=lo,hi=hi,tracks=len(s),no_wall=1-s.wall.mean() if len(s) else np.nan,wall=len(sw),wall_point=pw,DA=pw/max(ap,1),DA_err=np.sqrt(max(pw,1))/max(ap,1)*np.sqrt(1+pw/max(ap,1)),repeat=r,nrep=nr,trk_per_coinc=len(one)/max(g.coinc_D.sum(),1)))
R=pd.DataFrame(rows); R.to_csv('judge.csv',index=False)
for c in ('tracks','no_wall','wall','wall_point','DA','DA_err','repeat','trk_per_coinc'): print('---',c,'(all)'); print(R[R.sel=='all'].pivot(index='table',columns='lo',values=c).round(3).to_string())
