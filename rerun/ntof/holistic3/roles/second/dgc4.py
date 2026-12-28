"""dgc.py -- shared set-up: digitiser with all candidate fields kept (as pairs/r2/digi_t.py), the overlay triggers, track selection"""
import os,sys,json,re
P='/media/ucla/work/ntof_pass2'; D='/media/dylan/data/x17/ntof_cosmics'; O=P+'/holistic/digi/'
os.environ.update(X17_G4_W_MESH='35.1',X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE='/tmp/second_g4/base/',G4DIGI_OUT='/media/ucla/work/ntof_pass2/holistic2/geant/dig/tmp',G4DIGI_REDUCED=D+'/g4_angle/neutrons_ear2_he055e49',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
R='/home/dylan/PycharmProjects/nTof_x17'; sys.path[:0]=[R,R+'/rerun/ntof']; os.chdir(R)
import numpy as np,pandas as pd; from pathlib import Path
from ntof_cosmics.g4_digi import run_digi as RD,digitise as DG
RUN,SUB,TAG='run_145','stat090_0000','260805_14H06_000'; G4={'A':2,'C':3}; YX={'A':1.041,'C':1.014}; GAP={'A':27.7,'C':29.1}
ADC={'A':16.09,'C':float(re.search(r'events, adc/e ([\d.]+)',open(f'{P}/g4_sim/g4_C_ear2_he055e49_pass2.log').read()).group(1))}
SIMB={a:f'{P}/g4_sim/bundles/{a}_sim' for a in 'AC'}; BEAMB={a:f'{P.replace("pass2","pass1")}/bundles/pf/{a}_E2_beam' for a in 'AC'}
KS=('plane','rank','track_id','track_gated','p0','tan_theta','t0','q_sum','n_strips','n_flagged_strips','n_sig5','q_profile','split_child','rescued','chi2','dof')
_o=DG.reco_event
def keep(eid,W,ftst):
    from wft import reco as wreco
    f=wreco._worker_fit; box={}
    def ff(pl): r=f(pl); box['c']=[dict(c) for c in (r.get('_cand') or [])]; return r
    wreco._worker_fit=ff
    try: r=_o(eid,W,ftst)
    finally: wreco._worker_fit=f
    if r is not None:
        cv=lambda v: v.tolist() if hasattr(v,'tolist') else (v.item() if hasattr(v,'item') else v)
        r['cand']=json.dumps([{**{k:cv(c.get(k)) for k in KS if k in c},'ftst':int(ftst[c['plane']])} for c in box.get('c',[])],default=str)
    return r
DG.reco_event=keep
def tr(js):
    by={}
    for c in json.loads(js) if isinstance(js,str) else []:
        if (c.get('track_id') if c.get('track_id') is not None else -1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
    return [(d['x'],d['y']) for d in by.values() if len(d)==2]
def ok(x,y):          # the cuts of pairs/r2 (t0 <= 300 removes nothing in the data)
    return all([x['track_gated'] and y['track_gated'],abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5,x['t0']<=300 and y['t0']<=300,not(x['n_flagged_strips']>=x['n_strips'] or y['n_flagged_strips']>=.5*y['n_strips']),min(x['n_sig5'],y['n_sig5'])>=1])
def good(js): return [t for t in tr(js) if ok(*t)]
def install(arm):
    import ntof_recipe as NR; NR.install(arm,'pass2')
def init(b,state,arm): DG.worker_init(b,state,3); install(arm)
def pins(arm):
    from wft.calib import CalibrationBundle
    c=CalibrationBundle.load(SIMB[arm]); t=c.t0_abs['x']; return {int(k):float(v) for k,v in t.items()},RD.t0_pin_residuals(arm,t,Path(P+'/stage3_vt/tracks_run_145_stat090_0000.parquet')),float(c.v_drift)
