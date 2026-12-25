"""b_hv.py -- B's mesh/drift currents and voltages against its track fraction, acquisition by acquisition (hvmon copies)."""
import glob,json,numpy as np,pandas as pd,sys,matplotlib.pyplot as plt
H='/media/ucla/work/nTof_x17/gamma_flash/hvmon'; t=pd.read_parquet('cache/t2_tag.parquet').dropna(subset=['tag']); t['e']=t.own_ev/t.den; t=t[t.den>=200]
run=116; C=json.load(open(f'/media/dylan/data/x17/beam_july/runs/run_{run}/run_config.json')); F=sorted(glob.glob(f'{H}/run_{run}/*/hv_monitor.csv')); d=pd.concat([pd.read_csv(f) for f in F]); print(len(F),d.columns.tolist()[:8]); ts=pd.to_datetime(d.timestamp); print(ts.min(),ts.max(),ts.diff().median())
hv={D['name']:D.get('hv_channels') for D in C['detectors']}; print(hv)
f,ax=plt.subplots(5,1,figsize=(11,11),sharex=True); t0=pd.Timestamp('2026-08-01 00:00'); 
for a in 'ABCD':
    h=hv.get('mx17_'+a) or {}
    for k,(b,c) in h.items():
        v=pd.to_numeric(d[f'{b}:{c} vmon'],errors='coerce'); i=pd.to_numeric(d[f'{b}:{c} imon'],errors='coerce'); print(a,k,'V',np.nanpercentile(v,[0,1,50,99,100]).round(1),'I',np.nanpercentile(i,[0,1,50,99,100]).round(3))
        x=(ts-t0).dt.total_seconds()/3600
        if a=='B': ax[1 if k!='drift' else 3].plot(x,i,lw=.4); ax[2 if k!='drift' else 4].plot(x,v,lw=.4); ax[1 if k!='drift' else 3].set_ylabel(f'B {k} I'); ax[2 if k!='drift' else 4].set_ylabel(f'B {k} V')
g=t[(t.arm=='B')&(t.run==run)].sort_values('tag'); print(g[['tag','e']].head(3)); g['hh']=[(pd.Timestamp('20'+s[:2]+'-'+s[2:4]+'-'+s[4:6])-t0).total_seconds()/3600+int(s[7:9])+int(s[10:12])/60+int(s[-3:])*.0835 for s in g.tag]
ax[0].plot(g.hh,g.e,'.-',lw=.5,ms=3); ax[0].set_ylabel('B track fraction'); ax[0].set_xlim(0,8); ax[-1].set_xlabel('hours since 1 August 00:00'); f.tight_layout(); f.savefig('fig_B_hv.png',dpi=90)
