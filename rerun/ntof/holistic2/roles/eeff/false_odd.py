"""false.py -- false tracks of A and C against time, dedicated / parasitic, runs >= 84.  Per 1000 triggers.
own  = trigger of this arm; oth = trigger of another arm only (no wall signal of this arm at the trigger).
rnd  = tracks expected at random in the IN window (late window x width ratio)."""
from lib import *; import cr3
RR=cr3.ratio(); E=np.r_[1:13,14,16,18,20,25,30,50,76.].astype(float); O=[]
T=trg(['ms','ded','flags','trig_A','trig_C'],subs=[s for s in SUBS if RUN[s]>=84 and odd(s)]); T=T[T['flags']]; T['j']=np.digitize(T.ms,E)-1
for a in 'AC':
    q=pd.read_parquet(f'cache/q_{a}.parquet',columns=['ms','ded','own','wall','ok','in_','lt','s','h','point_like','trig_A','trig_B','trig_C','trig_D','t_arr_ns','q_total','si']); q=q[~q.point_like&(q.trig_A|q.trig_B|q.trig_C|q.trig_D)]; q=q[q.si%2==1]; q['j']=np.digitize(q.ms,E)-1; q['pt']=q.s.abs()<40; r=RR[a][0]
    for c in (0,1):
        for j in range(len(E)-1):
            t=T[(T.ded==bool(c))&(T.j==j)]; no,nx=t['trig_'+a].sum(),(~t['trig_'+a]).sum(); g=q[(q.ded==bool(c))&(q.j==j)]; o,x=g[g.own],g[~g.own&~g.wall]
            O.append(dict(arm=a,ded=c,lo=E[j],hi=E[j+1],n_own=no,own_in=1e3*o.in_.sum()/no,own_rnd=1e3*r*o['lt'].sum()/no,no_match=(o.in_&~o.ok).sum()/max(o.in_.sum(),1),far_match=(o.in_&o.ok&~o.pt).sum()/max((o.in_&o.ok).sum(),1),far_nomatch=(o.in_&~o.ok&~o.pt).sum()/max((o.in_&~o.ok).sum(),1),wall_seen_all=g.wall.mean(),
              oth_in=1e3*x.in_.sum()/nx,oth_rnd=1e3*r*x['lt'].sum()/nx,oth_exc=1e3*(x.in_.sum()-r*x['lt'].sum())/nx,oth_err=1e3*np.sqrt(x.in_.sum()+r*r*x['lt'].sum())/nx,oth_exc_pt=1e3*((x.in_&x.pt).sum()-r*(x['lt']&x.pt).sum())/nx))
O=pd.DataFrame(O); O.to_csv('false_odd.csv',index=False); print(O.round(3).to_string())
