"""fu_eff.py -- E1: early efficiency of the SECOND chamber (captrk/eff_early.csv, relative to late tracks) in the Al and 12B terms; weights = tracked own triggers of the first arm per ms and pulse class. The first chamber is in the counted triggers, the crossing term in the side band of the same slice. -> fu_eff.csv"""
import numpy as np,pandas as pd,glob,pyarrow.parquet as pq
E=pd.read_csv('../captrk/eff_early.csv'); b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); N=0; ed=np.arange(8,27.)
H={(a,c):np.zeros(18) for a in 'AC' for c in ('ded','par')}
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_r5/tracks_run_*.parquet')):
    if int(f.split('_run_')[1].split('_')[0])<84: continue
    c=['event_id','arm','t_since_flash_ns','gated','point_like','corner_fake','low_charge','trig_arm','intensity_e10','angle_calibrated']; have=set(pq.read_schema(f).names)
    if 'trig_arm' not in have: continue
    d=pd.read_parquet(f,columns=[x for x in c if x in have],filters=[('t_since_flash_ns','>=',8e6),('t_since_flash_ns','<',26e6)]); d=d[b(d.gated)&~b(d.point_like)&~b(d.corner_fake)&~b(d.low_charge)&b(d.angle_calibrated)&d.arm.isin(['A','C'])]; d=d[d.trig_arm.fillna(-1).astype(int)==d.arm.map(dict(A=0,C=2))].drop_duplicates(['event_id','arm'])
    for (a,cl),q in d.groupby([d.arm.astype(str),np.where(d.intensity_e10>=600,'ded','par')]): H[a,cl]+=np.histogram(q.t_since_flash_ns/1e6,ed)[0]
O=[]
for a in 'AC':
    o='C' if a=='A' else 'A'
    for lo,hi in ((8,12),(12,26)):
        s=n=r=0
        for cl in ('ded','par'):
            q=E[(E.arm==o)&(E.cls==cl)]
            for t in range(lo,hi): z=q[q.lo==t]; e=float(z.eff.iloc[0]) if len(z) else 1.; e5=float(z.eff_r5.iloc[0]) if len(z) else 1.; w=H[a,cl][t-8]; s+=w*e; r+=w*e5; n+=w
        O.append(dict(trigger=a,second=o,win=f'{lo}-{hi}',tracked_triggers=n,rel_eff_second=s/n,rel_eff_r5=r/n))
O=pd.DataFrame(O); O.to_csv('fu_eff.csv',index=False); print(O.round(3).to_string())
