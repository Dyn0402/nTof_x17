"""b_spark.py -- chamber B stacked on the time since the last recharge spark of its drift channel (drift current > 0.1 uA in hv_monitor.csv).
Event time = bunch index interpolated linearly over the HV-monitor span of the sub-run (~20 s accuracy)."""
import glob,csv,json,os,numpy as np,pandas as pd,sys
H='/media/ucla/work/nTof_x17/gamma_flash/hvmon'
reg={r['tag']:(int(r['run']),r['subrun']) for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv'))}
G=pd.read_parquet('cache/trg.parquet',columns=['run','tag','eventId','ms','bunch','is_flash','coinc_B']); G=G[(G.run!=79)&(G.run!=81)]; G['sub']=G.tag.map(lambda s:reg.get(s,(0,''))[1])
out=[];sp=[]
for (r,s),g in G.groupby(['run','sub']):
    f=f'{H}/run_{r}/{s}/hv_monitor.csv'
    if not os.path.exists(f): continue
    C=json.load(open(f'/media/dylan/data/x17/beam_july/runs/run_{r}/run_config.json')); h=[D['hv_channels'] for D in C['detectors'] if D['name']=='mx17_B'][0]['drift']; k=f'{h[0]}:{h[1]}'
    d=pd.read_csv(f,usecols=['timestamp',k+' imon',k+' vmon']); t=pd.to_datetime(d.timestamp).astype('int64').to_numpy()/1e9 if str(pd.to_datetime(d.timestamp).dtype).endswith('[ns]') else pd.to_datetime(d.timestamp).astype('datetime64[ns]').astype('int64').to_numpy()/1e9
    i=pd.to_numeric(d[k+' imon'],errors='coerce').to_numpy(); u=pd.to_numeric(d[k+' vmon'],errors='coerce').to_numpy(); hit=(i>0.1)|(u<692); st=t[hit&~np.r_[False,hit[:-1]]]; sp+=[(r,s,x) for x in st]
    g=g.sort_values('eventId'); b=(g.bunch.diff()!=0).cumsum().to_numpy(); g=g.assign(u=t[0]+(b-b[0])/max(b[-1]-b[0],1)*(t[-1]-t[0]))
    out.append(g[(g.ms>=20)&(g.is_flash!=1)])
E=pd.concat(out); S=np.sort([x[2] for x in sp]); i=np.searchsorted(S,E.u)-1; E['since']=np.where(i>=0,E.u-S[np.maximum(i,0)],np.nan); n=np.minimum(i+1,len(S)-1); E['to']=S[n]-E.u
pd.DataFrame(sp,columns=['run','sub','t']).to_csv('b_sparks.csv',index=False); print('sparks',len(S),'median spacing [min]',np.median(np.diff(S)[np.diff(S)<7200])/60)
E=E.rename(columns={'eventId':'ev'}); E[['run','tag','ev','ms','u','since','to','coinc_B']].to_parquet('cache/b_time.parquet')
