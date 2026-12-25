"""offtime.py -- post hoc: second tracks inside and outside |dt| = 120 ns against separation: late beam data, beam-off muons, digitised 12B; and data / simulation inside the prompt window -> offtime.csv, window.csv"""
from bench_ana import *; H2=P+'/holistic/pairs/'; ON=pd.read_csv(H2+'r2/own_n.csv'); FR=pd.read_csv(O+'sim_fraction.csv'); FR=FR[FR['count'].str.startswith('FROZEN')].set_index('arm').frac*1e3; F=pd.read_csv(O+'final.csv').set_index('arm'); E=np.array([0,24,40,80,120,180,400]); RI={'A':16.8,'C':10.3}; RTOT={'A':135,'C':84}; COS={'A':17,'C':15}; X=[];W_=[]
def pairs(d,k):
    g=d.sort_values('q_total',ascending=False).groupby(k); f=dict(n=('tb','size'),x1=('x_local','first'),x2=('x_local','last'),y1=('y_local','first'),y2=('y_local','last'),t1=('tb','first'),t2=('tb','last'),q1=('q_total','first'),q2=('q_total','last')); 
    for c in ('x_split_child','y_split_child'):
        if c in d: f[c]=(c,'any')
    g=g.agg(**f); g=g[g.n==2]; g['s']=np.maximum(abs(g.x1-g.x2),abs(g.y1-g.y2)); g['dt']=g.t2-g.t1; return g
b=pd.read_parquet(H2+'r2/own_pairs.parquet'); b=b[b.ms.between(25,76)]; c=pd.read_parquet(H2+'r2/pairs_tb_cosmic.parquet'); c=c[c.n==2]
for a in 'AC':
    B_=pairs(b[b.arm.astype(str)==a],'ev'); C_=pairs(c[c.arm.astype(str)==a],'ev'); N=ON[(ON.K==a)&(ON.b>=6)&(ON.ntr>=1)].n.sum()
    ev=pd.read_parquet(O+f'sim_events_{a}.parquet'); L=pd.read_parquet(O+f'sim_legs_{a}.parquet'); L=L[L.real&L.key.isin(ev[ev.nr>=2].key)].copy(); k={x:i for i,x in enumerate(L.key.unique())}; R=[]
    for q in L.itertuples():
        for p_,z in (('x',json.loads(q.cx)),('y',json.loads(q.cy))): R.append(dict(event_id=k[q.key],plane=p_,t0=z['t0'],q_profile=z['q_profile'],track_id=q.trk,ftst=z['ftst']))
    t=tb_of(pd.DataFrame(R),a); L['event_id']=L.key.map(k); L=L.merge(t[['event_id','track_id','tb']],left_on=['event_id','trk'],right_on=['event_id','track_id']); L=L.rename(columns=dict(x0='x_local',y0='y_local',q='q_total')); S=pairs(L,'key'); tn=pd.read_parquet(O+f'truth_{a}.parquet').kind.value_counts(); w=ev.set_index('key').kind.map(tn/ev.kind.value_counts()).reindex(S.index); w=w/w.sum()*FR[a]
    for nm,q,ww in (('late data /1e5',B_,1e5/N),('beam-off pairs, scaled to 337/1e5',C_,337/len(C_)),('digitised 12B /1e5',S,w)):
        for l,m in (('|dt|<120',abs(q.dt)<120),('120-240',abs(q.dt).between(120,240)),('>240',abs(q.dt)>240)): X.append([a,nm,l]+list(np.histogram(q.s[m],E,weights=(np.full(m.sum(),ww) if np.isscalar(ww) else ww[m]))[0])+[m.sum()])
    m=(abs(B_.dt)>240)&(B_.s<80); m2=(abs(C_.dt)>240)&(C_.s<80); print(a,'close off-time: weaker/stronger charge median %.2f (beam), %.2f (muons); weaker track later in %.2f / %.2f; split child in muons %.2f'%((B_.q2/B_.q1)[m].median(),(C_.q2/C_.q1)[m2].median(),(B_.dt[m]>0).mean(),(C_.dt[m2]>0).mean(),(C_.x_split_child.astype(float)+C_.y_split_child.astype(float)>0)[m2].mean()))
    # ratio in the prompt window
    on=(abs(B_.dt)<120).sum(); acc=w[abs(S.dt)<120].sum()/w.sum(); sh={'A':.945,'C':.867}[a]; D=on/N*1e5-RI[a]*2.4-COS[a]*.8; eD=np.hypot(on**.5/N*1e5,.2*RI[a]*2.4); pw=FR[a]*F.response[a]*1.03*acc; e=np.sqrt((eD/D)**2+F.rel_sim_stat[a]**2+F.rel_response[a]**2+F.rel_edges[a]**2+F.rel_plastic_born[a]**2+(.03/acc)**2); W_.append(dict(arm=a,data=D,data_err=eD,accept=acc,expected=pw,ratio=D/pw,err=D/pw*e))
X=pd.DataFrame(X,columns=['arm','sample','dt']+[f'{x}-{y} mm' for x,y in zip(E,E[1:])]+['n']); print(X.round(1).to_string()); X.to_csv(O+'offtime.csv',index=False); W_=pd.DataFrame(W_); print(W_.round(3).to_string()); W_.to_csv(O+'window.csv',index=False)
