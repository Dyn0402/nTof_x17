"""simlib.py -- digitised 12B (>=25 ms) and capture samples in the data's column names, same cuts as `gated` (predict.py ok())."""
import json,numpy as np,pandas as pd
B='/media/ucla/work/ntof_pass2/g4lib2/b12_digi/b12_%s.parquet'; K='/media/ucla/work/ntof_pass2/g4_sim/g4_%s_ear2_g3163d6b_pass2.parquet'
def tr(js):
    by={}
    for c in json.loads(js) if isinstance(js,str) else []:
        if c.get('track_id',-1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
    return [(d['x'],d['y']) for d in by.values() if len(d)==2]
def ok(x,y): return all([x['track_gated'] and y['track_gated'],abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5,x['t0']<=300 and y['t0']<=300,not(x['n_flagged_strips']>=x['n_strips'] or y['n_flagged_strips']>=.5*y['n_strips']),min(x['n_sig5'],y['n_sig5'])>=1])
def b12(a,kinds=('lone',)):
    R=pd.read_parquet(B%a); R=R[R.file.isin(kinds)].reset_index(drop=True); out=[]
    for i,c in enumerate(R.cand):
        T=[t for t in tr(c) if ok(*t)]; allc=json.loads(c) if isinstance(c,str) else []
        for x,y in T:
            r=dict(i=i,file=R.file[i],ntrk=len(T))
            for p,t in (('x',x),('y',y)):
                for k in ('p0','t0','q_sum','q_u50','n_strips','n_sig5'): r[f'{p}_{k}']=t[k]
                r[f'chi2dof_{p}']=t['chi2']/max(t['dof'],1); r['tan'+p]=t['tan_theta']; r[f'{p}_n_candidates']=sum(z['plane']==p for z in allc)
                m=abs(R[f'{p}_p0'][i]-t['p0'])<1e-6
                for k in ('q_u90','q_uend','n_seed','n_dropped'): r[f'{p}_{k}']=R[f'{p}_{k}'][i] if m else np.nan
            for k in ('tan_u','tan_v','u_mesh','v_mesh','edep_gap','dom_ke_gap'): r[k]=R[k][i]
            out.append(r)
    d=pd.DataFrame(out).astype({c:float for c in ['x_p0']}); return fin(d,R)
def fin(d,R):
    d['x_local']=-(d.x_p0-199.29); d['y_local']=d.y_p0-199.29; d['tany']=-d.tany
    d['q_total']=d.x_q_sum+d.y_q_sum; d['dtc_ns']=np.nan; return d
def cap(a):
    R=pd.read_parquet(K%a); q=lambda c:R[c].astype('boolean').fillna(False).astype(bool)
    d=R[q('x_quality_ok')&q('y_quality_ok')&(R.x_tan_theta.abs()<.5)&(R.y_tan_theta.abs()<.5)].copy()
    d['tanx'],d['tany']=d.x_tan_theta,d.y_tan_theta
    for p in 'xy': d['chi2dof_'+p]=d[p+'_chi2']/d[p+'_dof']
    return fin(d,R)
