"""zero.py -- time in the burst of every recorded DREAM trigger that is absent from combined_hits (zero hits). -> zero.parquet (run, sub, ntof, bunch, eventId, t_ms); the raw time stamp gives the distance to the previous trigger."""
import glob,os,numpy as np,pandas as pd
H='/media/ucla/work/ntof_pass2/holistic/match/'; O=[]
for a in sorted(glob.glob(H+'alltrig/*.parquet')):
    n=os.path.basename(a)[:-8]; T=pd.read_parquet(a,columns=['eventId','ts']).drop_duplicates('eventId').sort_values('eventId'); F=glob.glob(H+f'slimev/{n}_2*_events.parquet')
    E=pd.concat([pd.read_parquet(f,columns=['eventId','bunch','t_dream_ns','t_pred_ns']).assign(ntof=int(f.split('_')[-2])) for f in F]).drop_duplicates('eventId').sort_values('eventId'); M=T.merge(E,on='eventId',how='left'); z=M.bunch.isna().to_numpy()
    p=pd.Series(np.where(z,np.nan,np.arange(len(M)))).ffill().to_numpy(); ok=z&~np.isnan(p); i=np.flatnonzero(ok); q=p[i].astype(int); nx=pd.Series(np.where(z,np.nan,np.arange(len(M)))).bfill().to_numpy()[i]
    ts=M.ts.to_numpy(); 
    g=~z[1:]&~z[:-1]&(M.bunch.to_numpy()[1:]==M.bunch.to_numpy()[:-1]); dt_=np.diff(ts); g=g&(dt_>1e4)&(M.t_pred_ns.to_numpy()[:-1]>1e6); u=np.median((np.diff(M.t_pred_ns.to_numpy())/np.where(dt_==0,1,dt_))[g])
    t=(M.t_pred_ns.to_numpy()[q]+(ts[i]-ts[q])*u)/1e6; r=pd.DataFrame(dict(run=n.split('_')[1],sub=n.split('_',2)[2],ntof=M.ntof.to_numpy()[q],bunch=M.bunch.to_numpy()[q],eventId=M.eventId.to_numpy()[i],t_ms=t)); O.append(r[(r.t_ms>0)&(r.t_ms<80)]); 
    if len(O)%60==1: print(n,'unit',u,'zero',len(r),'inside burst',len(O[-1]),flush=True)
O=pd.concat(O); O['run']=O.run.astype(int); O.to_parquet('zero.parquet'); print(len(O)); print(np.histogram(O.t_ms,[0,5,10,12,14,16,20,25,30,40,50,60,70,76,80]))
