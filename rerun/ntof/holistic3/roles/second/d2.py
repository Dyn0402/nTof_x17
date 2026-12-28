"""d2.py -- data: own-trigger tracked events N, pairs (2 tracks, none point-like), randoms from triggers of B or D alone, their check with the own arrival-time sideband. -> pairs_beam.parquet, pairs_off.parquet, rand.parquet, norm.csv"""
from lib2 import *; from sept26_prelim_analysis import pass1_tracks as p1; import pyarrow.dataset as ds,sys
b=pd.read_parquet(S+'trk_beam.parquet'); o=pd.read_parquet(S+'trk_off.parquet'); R=dict(x_local='x',y_local='y',tanx='tx',tany='ty',q_total='q')
f=ds.field('t_since_flash_ns').cast('float64'); c=['run']+[f'trig_{a}' for a in 'ABCD']; t=p1.read_triggers(c+['t_since_flash_ns','no_mm_hit'],filter=(f>=25e6)&(f<76e6)); t['nrun']=t.run.str[4:].astype(int); t=t[t.nrun>=84]
for a in 'ABCD': t['trig_'+a]=t['trig_'+a].fillna(False).astype(bool)
bd=(t.trig_B|t.trig_D)&~t.trig_A&~t.trig_C; NS={h:int((bd&((t.nrun%2==0)==(h=='even'))).sum()) for h in ('even','odd')}; NS['all']=int(bd.sum()); print('silent triggers (B or D alone)',NS); OUT=[]; PB=[];PO=[];RR=[]
def pairs(d):
    d=d.rename(columns=R); d=d.assign(ev=d.groupby(['tag','event_id'],sort=False).ngroup()); n=d.groupby('ev').ev.transform('size'); N=d.ev.nunique(); q=d[n==2].sort_values(['ev','q'],ascending=[True,False]); i,j=q.iloc[::2].reset_index(drop=True),q.iloc[1::2].reset_index(drop=True); V=['x','y','tx','ty','q','q_rel','t_arr_ns','drift_len_mm','path_len_mm','f_min','point_like','corner_fake','x_split_child','y_split_child','x_rescued','y_rescued','x_n_strips','y_n_strips','x_chi2_ex','y_chi2_ex','track_id','ln_gain']
    p=i[['tag','run','nrun','event_id','arm','ms','wall_mv_this_arm','plastic_mv_this_arm','v_t']].copy()
    for v in V: p[v+'1']=i[v]; p[v+'2']=j[v]
    p['dt']=p.t_arr_ns2-p.t_arr_ns1; p['kept']=~(p.point_like1|p.point_like2); return p,N,q
for a in 'AC':
    g=b[b.arm==a]; ow=g.trig_this_arm.fillna(False).astype(bool); own=g[ow]; one=own[~own.duplicated(['tag','event_id'],keep=False)]; c0=np.median(one.x_local-ZM*one.tanx); c1=np.median(one.y_local-ZM*one.tany); print(a,'capsule from tracks x %.1f y %.1f'%(c0,c1),'width x',(np.subtract(*np.percentile(one.x_local-ZM*one.tanx,[84,16]))/2).round(1),'wrong sign',(np.subtract(*np.percentile(one.x_local+ZM*one.tanx,[84,16]))/2).round(1),'y',(np.subtract(*np.percentile(one.y_local-ZM*one.tany,[84,16]))/2).round(1),(np.subtract(*np.percentile(one.y_local+ZM*one.tany,[84,16]))/2).round(1))
    T=lambda k:g['trig_'+k].fillna(False).astype(bool); sl=g[(T('B')|T('D'))&~T('A')&~T('C')]
    for h,m,ms in (('all',own.nrun>0,sl.nrun>0),('even',own.nrun%2==0,sl.nrun%2==0),('odd',own.nrun%2==1,sl.nrun%2==1)):
        p,N,_=pairs(own[m]); p=geo(p,c0,c1); r=sl[ms&~sl.point_like]; k=r.t_arr_ns; ns=NS[h]; den=k.between(240,480).sum(); hi=(k>480).sum(); rate=1e5*(den/240*600+hi)/ns; er=1e5*np.hypot(den**.5/240*600,hi**.5)/ns; kp=p[p.kept]
        off=(abs(kp.dt)>240).sum(); pred=1e5*(den/240*(720-240-0)+0)/ns   # not used: see text
        OUT.append(dict(arm=a,half=h,N=N,pairs=len(kp),per1e5=1e5*len(kp)/N,err=1e5*len(kp)**.5/N,rand=rate,rand_err=er,late_own=1e5*off/N,late_own_err=1e5*off**.5/N,late_silent=1e5*((k>240).sum())/ns,late_silent_err=1e5*(k>240).sum()**.5/ns,c0=c0,c1=c1,prompt_silent=1e5*(k.between(-120,120)).sum()/ns))
        if h=='all': PB.append(p); q=r[k>240].rename(columns=R)[['arm','nrun','x','y','tx','ty','q','t_arr_ns','drift_len_mm','path_len_mm','f_min','q_rel']]; RR.append(q)
    p,N,_=pairs(o[(o.arm==a)&(o.nrun>=84)]); p=geo(p,c0,c1); PO.append(p.assign(N=N)); OUT.append(dict(arm=a,half='off',N=N,pairs=p.kept.sum(),per1e5=1e5*p.kept.sum()/N,err=1e5*p.kept.sum()**.5/N)); 
pd.concat(PB).to_parquet(S+'pairs_beam.parquet'); pd.concat(PO).to_parquet(S+'pairs_off.parquet'); pd.concat(RR).to_parquet(S+'rand.parquet'); O=pd.DataFrame(OUT); O.to_csv(S+'norm.csv',index=False); print(O.round(2).to_string())
