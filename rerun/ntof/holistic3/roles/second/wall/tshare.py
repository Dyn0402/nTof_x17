"""tshare.py -- data: share of own-arm triggers (A, C; plastic 3-7 MeV) that have a gated track >= 20 mm, against time; also by plastic energy"""
import glob,os,sys,numpy as np,pandas as pd,pyarrow.parquet as pq
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC
s3='../../stage3_r5/'; fl={os.path.basename(f)[:-8]:f for f in glob.glob('../../holistic/match/flags3/run_*.parquet')}; H=[]; TB=[2,3,4,5,7,10,14,18,22,28,36,45,80]
fs=sorted(glob.glob(s3+'**/*.parquet',recursive=True)); print(len(fs),fs[:2],pq.ParquetFile(fs[0]).schema.names[:80])
Q=[]
for f in fs[::3]:
    tag=os.path.basename(f)[7:-8]
    if tag not in fl: continue
    e=pd.read_parquet(fl[tag],columns=['eventId','t_ns','arm']+[f'{k}_{a}' for a in 'AC' for k in('wmv','wg','pmv','pb')]); t=pd.read_parquet(f,columns=['event_id','arm','gated','tan_sane','drift_len_mm','path_len_mm']); t=t[t.gated.astype(bool)]
    for a in 'AC':
        q=e[(e.arm=='ABCD'.index(a))&(e[f'pmv_{a}']>0)&(e[f'wmv_{a}']>0)]; pb=q[f'pb_{a}'].to_numpy(); m=q[f'pmv_{a}'].to_numpy(float); E=np.where(pb==0,SC.plastic_MeV(m,a+'1')[0],SC.plastic_MeV(m,a+'2')[0]) if len(q) else np.array([]); s=set(t.event_id[t.arm.astype(str)==a]); Q.append(pd.DataFrame(dict(a=a,ms=q.t_ns.to_numpy()/1e6,E=E,tr=[x in s for x in q.eventId])))
Q=pd.concat(Q); print(len(Q)); Q.to_parquet('wall/tshare.parquet')
Q['tb']=pd.cut(Q.ms,TB); 
for lo,hi in((3,7),(3,4.4),(4.4,6.4),(6.4,9)): z=Q[(Q.E>=lo)&(Q.E<hi)]; print(lo,hi); print(z.groupby(['a','tb'],observed=True).tr.agg(['size','mean']).unstack(0).round(3).to_string())
