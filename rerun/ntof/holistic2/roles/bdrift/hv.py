"""hv.py -- 1 Hz HV monitor of all runs -> cache/hv.parquet (drift and resist channels of A-D by run_config), unix time (local clock read as UTC, as b_spark.py)."""
import json,os,glob,numpy as np,pandas as pd
H='/media/ucla/work/nTof_x17/gamma_flash/hvmon'; R='/media/dylan/data/x17/beam_july/runs'
out=[];cfg=[]
for rd in sorted([x for x in glob.glob(H+'/run_*') if x.split('_')[-1].isdigit()],key=lambda s:int(s.split('_')[-1])):
    r=int(rd.split('_')[-1]); cf=f'{R}/run_{r}/run_config.json'
    if not os.path.exists(cf): print('no config',r); continue
    C=json.load(open(cf)); ch={D['name'][-1]:D.get('hv_channels') for D in C['detectors'] if D['name'].startswith('mx17_')}
    for f in sorted(glob.glob(rd+'/*/hv_monitor.csv')):
        s=f.split('/')[-2]
        try: d=pd.read_csv(f)
        except Exception as e: print(r,s,e); continue
        if len(d)==0: continue
        t=pd.to_datetime(d.timestamp).astype('datetime64[ns]').astype('int64').to_numpy()/1e9
        o=pd.DataFrame(dict(t=t)); o['run']=np.int16(r); o['sub']=s
        for a,h in ch.items():
            for k in ('drift','resist'):
                if not h or k not in h: continue
                b=f'{h[k][0]}:{h[k][1]}'
                for q in ('v0','vmon','imon'):
                    if f'{b} {q}' in d: o[f'{a}_{k[0]}_{q}']=pd.to_numeric(d[f'{b} {q}'],errors='coerce').astype('float32')
        out.append(o); cfg.append((r,s,C.get('beam_type'),C.get('target_type'),C.get('gas'),C.get('start_time'),len(o),t[0],t[-1]))
E=pd.concat(out,ignore_index=True); E['sub']=E['sub'].astype('category'); E=E.sort_values('t'); E.to_parquet('cache/hv.parquet')
c=pd.DataFrame(cfg,columns='run sub beam target gas start n t0 t1'.split()); c.to_csv('hv_subruns.csv',index=False)
g=E.groupby('run').agg(n=('t','size'),Bv0=('B_d_v0','median'),Bv0min=('B_d_v0','min'),Bv0max=('B_d_v0','max'),Bi=('B_d_imon','max'),Bimed=('B_d_imon','median'),Br=('B_r_imon','median'),Bmin=('B_d_vmon','min'),Ai=('A_d_imon','median'),Av=('A_d_v0','median'))
pd.set_option('display.width',200); print(g.to_string())
