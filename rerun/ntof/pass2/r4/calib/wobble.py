"""wobble.py -- do the 1-4 s excursions of C's (and D's) resistive voltage change tracks or charge?  Late own-arm triggers within 1 s of an excursion against the same sub-runs outside. -> wobble.csv"""
import pandas as pd,numpy as np
S=pd.read_csv('hv_state.csv',parse_dates=['t0','t1']); S=S[S.action.str.contains('1-4 s')&S['prod']]; R=[]
for a in 'CD':
    s=S[S.arm==a]; n=[0,0];k=[0,0];Q=[[],[]]
    for (run,sub),g in s.groupby(['run','subrun']):
        T=pd.read_parquet(f'triggers/triggers_run_{run}_{sub}.parquet',columns=['event_id','t_wall','t_since_flash_ns',f'trig_{a}']); T=T[T[f'trig_{a}']&(T.t_since_flash_ns>=26e6)]; d=pd.read_parquet(f'stage3_r4/tracks_run_{run}_{sub}.parquet',columns=['event_id','arm','gated','q_rel']); d=d[(d.arm==a)&d.gated].drop_duplicates('event_id').set_index('event_id').q_rel; T['q']=T.event_id.map(d); T['tr']=T.event_id.isin(d.index); i=np.zeros(len(T),bool)
        for x,y in zip(g.t0,g.t1): i|=((T.t_wall>=x.timestamp()-1)&(T.t_wall<=y.timestamp()+1)).to_numpy()
        for j,m in enumerate((~i,i)): n[j]+=m.sum(); k[j]+=T.tr[m].sum(); Q[j].append(np.log(T.q[m]).replace(-np.inf,np.nan).dropna())
    Q=[pd.concat(q) for q in Q]; p=[k[j]/n[j] for j in (0,1)]; R.append(dict(arm=a,excursions=len(s),triggers_inside=n[1],track_fraction_outside=p[0],track_fraction_inside=p[1],err=(p[1]*(1-p[1])/n[1])**.5,ln_charge_shift=Q[1].median()-Q[0].median(),ln_err=1.25*Q[1].std()/len(Q[1])**.5))
R=pd.DataFrame(R); print(R.round(4).to_string()); R.to_csv('wobble.csv',index=False)
