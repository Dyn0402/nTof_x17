"""blob.py -- compactness of every leg: f3 = share of the fitted charge in the best 3 neighbouring drift bins (180 ns), per view and the smaller of the two; tc = time of that maximum (after the column time zero).  Uses the profile of the fit, no waveforms. -> leg_{beam,cosmic,digi,single}.parquet, one row per leg"""
import numpy as np,pandas as pd,json; O='/media/ucla/work/ntof_pass2/holistic/close/'
def f3(p,n=3):
    p=np.clip(np.asarray(p,float),0,None); s=p.sum()
    if s<=0: return np.nan,np.nan
    c=np.convolve(p,np.ones(n),'full')[n-1:]; c=np.r_[c,[0]*(len(p)-len(c))][:len(p)]; k=c.argmax(); return c[k]/s,(np.arange(k,min(k+n,len(p)))+.5)@p[k:k+n]/max(c[k],1e-9)*60
def legs(c):
    s=c[(c.track_id>=0)&c.q_profile.notna()].copy(); v=[f3(p) for p in s.q_profile]; s['f']=[x[0] for x in v]; s['tc']=[x[1] for x in v]; s['tc']+=s.t0; K=['tag','arm','event_id','track_id']
    w=[s[s.plane==p].drop_duplicates(K).set_index(K)[['f','tc','q_sum','p0','tan_theta','t0','n_sig5']].add_prefix(p+'_') for p in 'xy']; w=w[0].join(w[1],how='inner').reset_index(); w['f']=w[['x_f','y_f']].min(axis=1); w['q']=w.x_q_sum+w.y_q_sum; w['dtc']=w.x_tc-w.y_tc; return w
def digic():
    import sys; D='/media/ucla/work/ntof_pass2/holistic/digi/'; P=pd.read_parquet(O+'pair_digi.parquet'); R=[]
    for a in 'AC':
        L=pd.read_parquet(D+f'sim_legs_{a}.parquet'); q=P[P.arm==a]; k=dict(zip(q.key,q.event_id)); L=L[L.key.isin(k)&L.real]
        for r in L.itertuples():
            for p,z in (('x',json.loads(r.cx)),('y',json.loads(r.cy))): R.append({**z,'plane':p,'event_id':k[r.key],'track_id':r.trk,'arm':a,'tag':'digi'})
    return pd.DataFrame(R)
if __name__=='__main__':
    for nm in ('beam','cosmic','single','digi'):
        w=legs(digic() if nm=='digi' else pd.read_parquet(O+f'cand_{nm}.parquet')); w.to_parquet(O+f'leg_{nm}.parquet',index=False)
        if nm=='single': 
            e=pd.read_parquet(O+'ev_single.parquet')[['tag','arm','event_id','track_id']]; w=w.merge(e); 
            for a in 'AC': print('single',a,(100*np.histogram(w[w.arm==a].f,np.arange(0,1.01,.1))[0]/(w.arm==a).sum()).round(2))
        else:
            p=pd.read_parquet(O+f'pair_{nm}.parquet'); K=['tag','arm','event_id']
            for i in '12': p=p.merge(w[K+['track_id','f','x_f','y_f','x_tc','y_tc','dtc']].rename(columns={k:k+i for k in ('track_id','f','x_f','y_f','x_tc','y_tc','dtc')}),on=K+['track_id'+i],how='left')
            p['fm']=p[['f1','f2']].max(axis=1); p.to_parquet(O+f'pairb_{nm}.parquet',index=False)
            for a in 'AC':
                q=p[p.arm==a];A=abs(q['dt'])
                for l,m in (('off close',(A>240)&(q.s<80)),('off far',(A>240)&(q.s>120)),('in close',(A<120)&(q.s<80)),('in far',(A<120)&(q.s>120))): h=np.histogram(q[m].fm,np.arange(0,1.01,.1),weights=q[m].wt if 'wt' in q else None)[0]; print(nm,a,l,m.sum(),(100*h/h.sum()).round(0).astype(int))
