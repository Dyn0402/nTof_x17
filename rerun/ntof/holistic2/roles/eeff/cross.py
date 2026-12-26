"""cross.py PART NPART -- candidate A-C crossing electrons.  One row per (event, tag arm): tag = gated track, |t_arr| free, line extrapolated to mesh, wall and plastic of the opposite arm.
Tag wall hit and probe pair (wall group sum + bar within 8 ns) are taken in two windows of the trigger's own record: ON |x| < 10 ns, OFF 60 < x < 560 ns, and in the +100 us control (CTL -900..900).
-> cache/x/<sub>.parquet: s (miss of the capsule axis), predicted places, for the probe pair in each window: number of pairs, number at each place (group, bar) as a bit mask, energy; the same for the tag wall."""
import sys; from lib import *
Z={'A':239.6,'C':-239.6}; EDW={'A':18.,'C':24.}; EDP={'A':95.,'C':125.}
def pairs(h):
    """wall group sums near every plastic hit"""
    p=h[h.det==1]; w=h[h.det==0].copy(); w['g']=(w.ch-1)//2
    m=p[['ev','ctl','ch','mv','x']].rename(columns=dict(ch='bar',mv='pm',x='xp')).reset_index(drop=True); m['i']=np.arange(len(m)); m=m.merge(w[['ev','ctl','g','mv','x']],on=['ev','ctl']); m=m[(m.x-m.xp).abs()<8]
    g=m.groupby(['i','g']).agg(ev=('ev','first'),ctl=('ctl','first'),bar=('bar','first'),pm=('pm','first'),xp=('xp','first'),wm=('mv','sum'),xw=('x','mean')).reset_index(); g['bar']-=1; return g
def walls(h):
    w=h[h.det==0].copy(); w['g']=(w.ch-1)//2; w=w.sort_values(['ev','ctl','g','x']); new=(w.ev.diff()!=0)|(w.ctl.diff()!=0)|(w.g.diff()!=0)|(w.x.diff()>12); w['i']=new.cumsum(); return w.groupby('i').agg(ev=('ev','first'),ctl=('ctl','first'),g=('g','first'),wm=('mv','sum'),x=('x','mean')).reset_index()
WIN=dict(on=lambda x,c:(c==0)&(x.abs()<10),off=lambda x,c:(c==0)&(x>60)&(x<560),ctl=lambda x,c:(c==1)&(x.abs()<900))
def one(s):
    k=pd.read_parquet(f'cache/k/{s}.parquet'); k=k[k.gated&~k.point_like&k.arm.isin(['A','C'])].copy(); t=pd.read_parquet(f'cache/t/{s}.parquet',columns=['ev','ded','tag','trig_A','trig_B','trig_C','trig_D']); k=k.merge(t,on='ev')
    q=(SRC[1]-k.p0_z)/k.d_z; k['s']=k.p0_x+q*k.d_x-SRC[0]; k['h']=k.p0_y+q*k.d_y; h=pd.read_parquet(f'cache/h/{s}.parquet'); L=[]
    for a,p in (('A','C'),('C','A')):
        d=k[k.arm==a].reset_index(drop=True); d['n_tag']=d.groupby('ev').ev.transform('size')
        for nm,zz in (('m',239.6),('w',332.),('p',422.5)):
            u=(np.sign(Z[p])*zz-d.p0_z)/d.d_z; d[nm+'x']=d.p0_x+u*d.d_x; d[nm+'y']=d.p0_y+u*d.d_y
        u=(np.sign(Z[a])*332-d.p0_z)/d.d_z; d['twx']=d.p0_x+u*d.d_x; d['twy']=d.p0_y+u*d.d_y
        d=d[(d.mx.abs()<165)&(d.my.abs()<165)&(d.wx.abs()<230)]; d=d[d.ev.isin(h.ev[(h.arm==p)&(h.det==1)&(h.mv>EDP[p])])]
        d=d[['ev','arm','ms','ded','tag','tid','n_tag','s','h','mx','my','wx','wy','px','py','twx','twy','p0_x','p0_y','tanx','tany','q_rel','t_arr_ns','trig_A','trig_B','trig_C','trig_D']]
        P=pairs(h[(h.arm==p)&h.ev.isin(d.ev)]); P=P[(P.pm>EDP[p])&(P.wm>EDW[p])]; W=walls(h[(h.arm==a)&h.ev.isin(d.ev)]); W=W[W.wm>10]
        for n,f in WIN.items():
            x=P[f(P.xp,P.ctl)]; x=x.assign(bit=2**(x.g*2+x.bar).astype(int)); u=x.drop_duplicates(["ev","bit"]).groupby("ev").bit.sum(); d['pb_'+n]=d.ev.map(u).fillna(0).astype('int16'); d['pn_'+n]=d.ev.map(x.groupby('ev').i.nunique()).fillna(0).astype('int8'); 
            x=W[f(W.x,W.ctl)]; x=x.assign(bit=2**x.g.astype(int)); u=x.drop_duplicates(["ev","bit"]).groupby("ev").bit.sum(); d['tb_'+n]=d.ev.map(u).fillna(0).astype('int8')
        x=P[WIN['on'](P.xp,P.ctl)].sort_values('wm').drop_duplicates('ev',keep='last').set_index('ev'); d['pm']=d.ev.map(x.pm); d['pw']=d.ev.map(x.wm); d['px_t']=d.ev.map(x.xw); x=W[WIN['on'](W.x,W.ctl)].sort_values('wm').drop_duplicates('ev',keep='last').set_index('ev'); d['tw_t']=d.ev.map(x.x); d['tw_m']=d.ev.map(x.wm)
        o=k[k.arm==p][['ev','p0_x','p0_y','tanx','tany','q_rel','t_arr_ns','s']].rename(columns=dict(p0_x='ox',p0_y='oy',tanx='otx',tany='oty',q_rel='oq',t_arr_ns='ot',s='os')); m=d[['ev','tid','mx','my']].merge(o,on='ev'); m['dd']=np.hypot(m.ox-m.mx,m.oy-m.my); m=m.sort_values('dd').drop_duplicates(['ev','tid']); d=d.merge(m.drop(columns=['mx','my']),on=['ev','tid'],how='left'); L.append(d)
    d=pd.concat(L); d['si']=SI[s]; d.to_parquet(f'cache/x/{s}.parquet',index=False); return len(d)
if __name__=='__main__':
    p,n=map(int,sys.argv[1:3]); os.makedirs('cache/x',exist_ok=True)
    for i,s in enumerate(SUBS):
        if i%n==p and not os.path.exists(f'cache/x/{s}.parquet'):
            r=one(s)
            if i%30==p: print(i,s,r,flush=True)
