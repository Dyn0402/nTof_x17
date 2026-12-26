"""hv.py -- own scan of all hv_monitor.csv: gaps, set-value changes, deviations from the set value (A, C, D drift 9:0,2,3; resistive 5:1,3,4; B too), with the triggers recorded inside -> hv_events.csv, hv_gaps.csv"""
from cm import *; import pandas as pd,numpy as np,re
H='/media/ucla/work/nTof_x17/gamma_flash/hvmon'; CH={'A':('9:0','5:1'),'B':('9:1','5:2'),'C':('9:2','5:3'),'D':('9:3','5:4')}; E=[];G=[];S=[]
fs=sorted(glob.glob(TR+'*.parquet')); 
for f in fs:
    k=os.path.basename(f)[9:-8]; run,sub=k[:k.index('_',4)],k[k.index('_',4)+1:]; tw=np.sort(pd.read_parquet(f,columns=['t_wall']).t_wall.to_numpy())
    d=pd.read_csv(f'{H}/{run}/{sub}/hv_monitor.csv',low_memory=False); s=pd.to_datetime(d.timestamp).astype('datetime64[ns]').astype('int64').to_numpy()/1e9; o=np.argsort(s,kind='stable'); s=s[o]; d=d.iloc[o]
    n=lambda a,b:int(np.searchsorted(tw,b)-np.searchsorted(tw,a))
    # log coverage of the triggers: distance of each trigger to the nearest log row
    i=np.searchsorted(s,tw); near=np.minimum(np.abs(tw-s[np.clip(i,0,len(s)-1)]),np.abs(tw-s[np.clip(i-1,0,len(s)-1)])); G.append(dict(key=k,ntrig=len(tw),uncovered_5s=int((near>5).sum()),uncovered_30s=int((near>30).sum()),log_start_minus_first=s[0]-tw[0],log_stop_minus_last=s[-1]-tw[-1],max_gap=float(np.diff(s).max())))
    for a,(dr,rs) in CH.items():
        for kind,c in(('drift',dr),('resistive',rs)):
            v0,v,im,p=(pd.to_numeric(d[f'{c} {x}'],errors='coerce').to_numpy(float) for x in('v0','vmon','imon','power')); S.append(dict(key=k,arm=a,kind=kind,v0_min=np.nanmin(v0),v0_max=np.nanmax(v0),v_med=np.nanmedian(v),i_med=np.nanmedian(im),i_max=np.nanmax(im),nan=int(np.isnan(v).sum())))
            bad=~(np.abs(v-v0)<=(3 if kind=='drift' else 1.5))|(p==0)
            j=np.flatnonzero(bad); 
            if not len(j): continue
            for q in np.split(j,np.flatnonzero(np.diff(s[j])>3)+1): E.append(dict(key=k,arm=a,kind=kind,t0=s[q[0]],dur=s[q[-1]]-s[q[0]]+1,vmin=np.nanmin(v[q]) if np.isfinite(v[q]).any() else np.nan,v0=v0[q[0]],imax=np.nanmax(im[q]) if np.isfinite(im[q]).any() else np.nan,ntrig=n(s[q[0]]-.5,s[q[-1]]+1.5)))
E=pd.DataFrame(E);G=pd.DataFrame(G);S=pd.DataFrame(S);E['time']=pd.to_datetime(E.t0,unit='s').dt.floor('s'); E.to_csv('hv_events.csv',index=False);G.to_csv('hv_gaps.csv',index=False);S.to_csv('hv_set.csv',index=False)
print(G[['ntrig','uncovered_5s','uncovered_30s']].sum()); print(G.sort_values('uncovered_5s',ascending=False).head(12).to_string()); print(S.groupby(['arm','kind'])[['v0_min','v0_max','v_med','i_med','i_max','nan']].agg(['min','max']).to_string())
print(E.groupby(['arm','kind',pd.cut(E.dur,[0,1.5,4.5,10,60,1e5])],observed=True).agg(n=('dur','size'),s=('dur','sum'),trig=('ntrig','sum'),vmin=('vmin','min')).to_string())
print(E[(E.arm!='B')&(E.dur>=4)&(E.ntrig>0)].to_string())
