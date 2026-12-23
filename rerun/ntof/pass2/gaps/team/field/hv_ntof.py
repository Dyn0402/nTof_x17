"""Drift/resist vmon, imon of A-D for every n_TOF sub-run (hvmon copies), channel map from run_config.json."""
import glob, json, os, numpy as np, pandas as pd
H='/media/ucla/work/nTof_x17/gamma_flash/hvmon'; RC=['/media/dylan/data/x17/beam_july/runs','/media/ucla/work/ntof_pass1/runs']
rows=[]; maps={}
for f in sorted(glob.glob(H+'/run_*/*/hv_monitor.csv')):
    run,sub=f.split('/')[-3:-1]
    if not run[4:].isdigit(): continue
    cfg=[p for p in ([f'{r}/{run}/run_config.json' for r in RC]+[f'{H}/{run}/run_config.json']) if os.path.exists(p)]
    if not cfg: rows.append(dict(run=run,sub=sub,arm='?')); continue
    C=json.load(open(cfg[0])); 
    try: d=pd.read_csv(f)
    except Exception: continue
    for D in C['detectors']:
        hc=D.get('hv_channels') or {}
        if 'drift' not in hc: continue
        for k in hc:
            b,c=hc[k]; n=f'{b}:{c}'
            if n+' vmon' not in d: continue
            v,i,v0=[pd.to_numeric(d[f'{n} {q}'],errors='coerce').to_numpy(float) for q in ('vmon','imon','v0')]
            on=np.abs(v-v0)<5
            rows.append(dict(run=int(run[4:]),sub=sub,t=d.timestamp.iloc[0],arm=D['name'],kind=k,ch=n,n=len(v),fon=on.mean(),v0=np.median(v0),v=np.median(v[on]) if on.any() else np.nan,vmin=np.min(v[on]) if on.any() else np.nan,vmax=np.max(v[on]) if on.any() else np.nan,i=np.median(i[on]) if on.any() else np.nan,i16=np.quantile(i[on],.05) if on.any() else np.nan,i84=np.quantile(i[on],.95) if on.any() else np.nan))
R=pd.DataFrame(rows); R.to_parquet('hv_ntof.parquet'); 
D=R[R.kind=='drift']; print(D.groupby(['arm','ch','v0']).agg(nsub=('run','size'),r0=('run','min'),r1=('run','max'),v=('v','median'),vlo=('vmin','min'),vhi=('vmax','max'),i=('i','median'),imin=('i','min'),imax=('i','max'),i05=('i16','min'),i95=('i84','max')).to_string())
S=R[(R.kind!='drift')&(R.run>=79)]; print(S.groupby(['arm','kind','ch','v0']).agg(nsub=('run','size'),r0=('run','min'),r1=('run','max'),v=('v','median'),i=('i','median'),imax=('i','max')).to_string())
