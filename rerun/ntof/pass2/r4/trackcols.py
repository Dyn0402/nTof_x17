# -*- coding: utf-8 -*-
"""trackcols.py -- the per-track columns that stage3_r4 adds (Dylan 2026-12-26, PLAN_NEXT part A).  Calibration files: cal/ (written by calib.py, hvlist.py).

hv_ok                  the chamber's drift and resistive voltages were nominal at the time of the trigger (cal/hv_exclude.csv).  B is never excluded.
b_since_dip_s          B only: seconds since the last recharge pulse the HV monitor saw (cal/b_recharge.csv; it misses about 1 in 3).
b_quality, b_clean, b_v_cathode, b_v_state, b_v_sd, b_since_recharge_s, b_tanx, b_tany, b_sig_tanx, b_sig_tany, b_miss_mm
                       B, beam runs (role bdrift, out/b_tracks.parquet): class I-V by the drift velocity of the pulse, cathode voltage [V], velocity on the pointing
                       scale [um/ns] (true velocity = /0.958), the tangents corrected with it and the error B adds.  tanx/tany of B stay null, as before; the
                       uncorrected value at 42.6 um/ns stays in tan_raw_x_frozen.  Use b_tanx/b_tany with gated (= class I-III and clean).
ln_gain, q_rel         A, C, D beam rows: ln of the gas-gain correction (acquisition + 8 mm position map + time since the flash) and the corrected charge per
                       path length in units of the median late track.  gain_src: 1 acquisition measured, 2 interpolated between acquisitions, 0 none.
t_arr_ns, t_arr_err_ns arrival time of the track against its trigger, and its 68 % error (A, C, D).  0 = in time.  Meaningless for point-like tracks.
x_f, y_f, f_min        share of the fitted charge in the densest 180 ns, per view, and the smaller of the two; point_like = f_min >= 0.85 (X-ray points)
corner_fake            false-track corners (cal/corners.csv)
d_early                chamber D, beam, time since the flash < 26 ms (or unknown)
x_chi2_ex, y_chi2_ex   ln(chi2/dof) minus its median at the same charge of the view (cal/chi2_ref.csv); chi2_ex = the larger
"""
import glob,hashlib,json,os
from pathlib import Path
import numpy as np,pandas as pd
CAL=Path(os.environ.get('X17_R4_CAL',Path(__file__).resolve().parent/'cal')); F_POINT=0.85; D_EARLY_MS=26.; GAIN_ARMS='ACD'; NF=['t0','q5','q10','q25','q50','q75','q90','q95']; _C={}
def _load(n,fn):
    if n not in _C: _C[n]=fn(CAL/n)
    return _C[n]
def md5(): return {p.name:hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(CAL.glob('*.*'))}
def epoch(s): return pd.to_datetime(s).astype('datetime64[ns]').astype('int64').to_numpy()/1e9
from sept26_prelim_analysis.pass1_tracks import hv_ok
def since_recharge(t_wall):
    s=np.sort(_load('b_recharge.csv',pd.read_csv).t.to_numpy(float)); t=np.asarray(t_wall,float); i=np.searchsorted(s,t)-1; r=np.where((i>=0)&np.isfinite(t),t-s[np.maximum(i,0)],np.nan); r[r>4*3600]=np.nan; return r
def ln_gain(arm,tag,x,y,ms):
    """(ln gain, src) for rows of ONE arm"""
    G=_load('gain_tag.csv',pd.read_csv); g=G[G.arm==arm].set_index('tag'); m=_load(f'gainmap_{arm}.csv',lambda p:pd.read_csv(p).set_index('c').iloc[:,0]); f=_load('gain_flash.csv',pd.read_csv); f=f[(f.arm==arm)&(f.ms>=8)].sort_values('ms')
    c=pd.Series(((np.nan_to_num(x)+200)//8).astype(int)*100+((np.nan_to_num(y)+200)//8).astype(int)); tg=pd.Series(np.asarray(tag))
    return tg.map(g.g).to_numpy(float)+c.map(m).fillna(0.).to_numpy()+np.interp(ms,f.ms,f.dg),tg.map(g.src).fillna(0).to_numpy('int8')
def arrival(arm,F,cosmic):
    """F: x_/y_ ftst and features of one arm. Returns (time, error)"""
    A=_load('arrival.json',lambda p:json.load(open(p)))[arm]; X=np.empty((len(F),16))
    for i,p in enumerate('xy'):
        k=F[p+'_ftst'].fillna(-1).astype(int).to_numpy(); M=np.full((8,8),np.nan)
        for s,v in A['phase'][p].items(): M[int(s)]=v
        X[:,i*8:i*8+8]=F[[f'{p}_{n}' for n in NF]].to_numpy(float)-M[np.where((k>=0)&(k<7),k,7)]
    t=np.clip(X-np.array(A['med']),-600,600)@np.array(A['w'])-(A['cosmic_offset'] if cosmic else 0.); q=np.log(np.maximum((F.x_q_sum+F.y_q_sum).to_numpy(float),1.)); E=A['err']; f=np.fmin(F.x_f.to_numpy(float),F.y_f.to_numpy(float))
    i=np.clip(np.digitize(q,E['lnq_edges'])-1,0,len(E['lnq_edges'])-2); j=np.clip(np.digitize(f,E['f_edges'])-1,0,len(E['f_edges'])-2); return t,np.where(np.isfinite(t),np.array(E['s68'])[i,j],np.nan)
def chi2_excess(arm,view,chi2dof,q):
    r=_load('chi2_ref.csv',pd.read_csv); r=r[(r.arm==arm)&(r['view']==view)]
    with np.errstate(all='ignore'): return np.log(chi2dof)-np.interp(np.log(np.maximum(q,100.)),r.lnq,r.ln_med)
def add(d,run,beam,F,info):
    n=len(d); arm=d.arm.to_numpy(); ms=d.t_since_flash_ns.to_numpy(float)/1e6; f4=lambda:np.full(n,np.nan,'f4')
    ok=np.ones(n,bool); 
    for a in 'ACD': m=arm==a; ok[m]=hv_ok(d.t_wall.to_numpy()[m],a)
    d['hv_ok']=ok; s=f4(); m=arm=='B'; s[m]=since_recharge(d.t_wall.to_numpy()[m]); d['b_since_dip_s']=s
    if F is not None:
        F=F.copy(); F['tag']=F.tag.astype(str); F['arm']=F.arm.astype(str); K=['tag','arm','event_id','track_id']; assert not F.duplicated(K).any(); X=d[K].merge(F,on=K,how='left',validate='m:1')
        dt=np.nanmax(np.abs(X.x_t0.to_numpy(float)-d.x_t0.to_numpy(float))) if X.x_t0.notna().any() else 0.; assert dt<.01,dt
        info['rows_ACD_without_profile']=int((X.x_f.isna().to_numpy()&(arm!='B')).sum())
    lg,qr,ta,te,xf,yf=(f4() for _ in range(6)); src=np.zeros(n,'int8'); cx={'x':f4(),'y':f4()}
    if F is not None: xf[:]=X.x_f; yf[:]=X.y_f
    for a in GAIN_ARMS:
        m=arm==a
        if not m.any(): continue
        e=d[m]
        if beam:
            g,z=ln_gain(a,e.tag,e.x_local.to_numpy(float),e.y_local.to_numpy(float),ms[m]); lg[m]=g; src[m]=np.where(np.isfinite(g),z,0)
            qr[m]=(e.x_q_sum+e.y_q_sum).to_numpy(float)/np.sqrt(1+e.tanx.to_numpy(float)**2+e.tany.to_numpy(float)**2)/np.exp(g)
        if F is not None: ta[m],te[m]=arrival(a,X[m],not beam)
        for v in 'xy': cx[v][m]=chi2_excess(a,v,e[f'chi2dof_{v}'].to_numpy(float),e[f'{v}_q_sum'].to_numpy(float))
    d['ln_gain'],d['gain_src'],d['q_rel'],d['t_arr_ns'],d['t_arr_err_ns'],d['x_f'],d['y_f']=lg,src,qr,ta,te,xf,yf
    d['f_min']=np.minimum(xf,yf); d['point_like']=np.nan_to_num(d.f_min.to_numpy())>=F_POINT
    c=_load('corners.csv',pd.read_csv); b=np.zeros(n,bool); x,y=d.x_local.to_numpy(float),d.y_local.to_numpy(float)
    for r in c.itertuples(): b|=(arm==r.arm)&(x>=r.x0)&(x<r.x1)&(y>=r.y0)&(y<r.y1)&(run>=r.run0)&(run<=r.run1)
    d['corner_fake']=b; d['d_early']=(arm=='D')&beam&~(ms>=D_EARLY_MS); d['x_chi2_ex'],d['y_chi2_ex']=cx['x'],cx['y']; d['chi2_ex']=np.fmax(cx['x'],cx['y']); return d

B_TRACKS=os.environ.get('X17_B_TRACKS','/media/ucla/work/ntof_pass2/holistic2/bdrift/out/b_tracks.parquet')
_B={'quality':'b_quality','clean':'b_clean','V_cathode':'b_v_cathode','v_state':'b_v_state','v_sd':'b_v_sd','s_since_recharge':'b_since_recharge_s','tanx':'b_tanx','tany':'b_tany','sig_tanx':'b_sig_tanx','sig_tany':'b_sig_tany','miss_mm':'b_miss_mm'}
def add_b(d,run,subrun,beam,info):
    """join role bdrift's result to the rows of B; rows of A, C and D get nulls and are otherwise untouched"""
    K=['tag','event_id','track_id']; isb=(d.arm=='B').to_numpy(); n=len(d)
    if beam:
        b=pd.read_parquet(B_TRACKS,columns=K+list(_B),filters=[('run','==',run),('subrun','==',subrun)]); b['tag']=b.tag.astype(str); assert not b.duplicated(K).any()
        x=d.loc[isb,K].merge(b,on=K,how='left',validate='1:1',indicator=True); hit=(x._merge=='both').to_numpy(); assert hit.sum()==len(b),(run,subrun,int(hit.sum()),len(b))
        # bdrift keys the state of a pulse on (run, subrun, bunch) without the n_TOF run; where one DREAM sub-run holds the same bunch number twice the velocity is that of another pulse (ref_tables 2026-12-26)
        bad=_load('b_bad_pulses.csv',pd.read_csv); bad=bad[(bad.run==run)&(bad.subrun==subrun)].bunch; z=d.bunch[isb].isin(bad).to_numpy()
        if z.any(): x.loc[z,list(_B)]=None; info['b_ambiguous_pulse_rows']=int(z.sum())
        e=d[isb]; fit=(e.x_quality_ok.astype(bool)&e.y_quality_ok.astype(bool)).to_numpy(); tm=e.t_since_flash_ns.notna().to_numpy()
        info.update(b_rows=int(isb.sum()),b_matched=int(hit.sum()),b_unmatched_bad_fit=int((~hit&~fit).sum()),b_unmatched_no_time=int((~hit&fit&~tm).sum()),b_unmatched_other=int((~hit&fit&tm).sum()))
    for c,o in _B.items():
        if c=='quality': v=np.full(n,None,object)
        elif c=='clean': v=np.zeros(n,bool)
        else: v=np.full(n,np.nan,'f4')
        if beam: v[isb]=x[c].astype(object).where(x[c].notna(),None).to_numpy() if c=='quality' else x[c].astype('boolean').fillna(False).to_numpy(bool) if c=='clean' else x[c].to_numpy('f4')
        d[o]=pd.Series(v,index=d.index,dtype='string') if c=='quality' else v
    if beam: g=d.gated.to_numpy(bool).copy(); g[isb]=(d.b_quality.isin(['I','II','III'])&d.b_clean).to_numpy(bool)[isb]; d['gated']=g; info['b_gated']=int(g[isb].sum())
    return d
