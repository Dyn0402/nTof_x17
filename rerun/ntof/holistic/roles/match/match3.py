"""match3.py -- final trigger match with the re-timed scintillators (flags3), whole campaign.
leg = wall group sum > 0.85 edge / plastic bar > 0.85 edge within +-20 ns; matched2 = both legs in one arm and |tp-tw| < 6 ns. -> match3_t.csv (time bins x pulse type), match3_seg.csv, match3_bunch.parquet, unm2.parquet (the unmatched)"""
from common import *; import pandas as pd,numpy as np
WE=dict(A=26,B=35,C=38,D=37);PE=dict(A=112,B=136,C=151,D=130); TB=np.array([.9,2,3,5,7,10,15,20,25,30,40,50,60,76])
bt=pd.read_parquet('bunch_all.parquet')[['run','subrun','ntof_run','bunch','intensity_e10']]; TT=[];SS=[];BB=[];UU=[];DT=[]
def legs(d,pre,fr=.85):
    W=np.column_stack([d[f'{pre}wmv_{a}'].values>fr*WE[a] for a in'ABCD']);Q=np.column_stack([d[f'{pre}pmv_{a}'].values>fr*PE[a] for a in'ABCD'])
    dt=np.column_stack([d[f'{pre}tp_{a}'].values-d[f'{pre}tw_{a}'].values for a in'ABCD']); return W,Q,W&Q&(np.abs(dt)<6),dt
for run,sub in subruns():
    d=pd.read_parquet(f'flags3/{run}_{sub}.parquet').merge(bt[(bt.run==run)&(bt.subrun==sub)][['ntof_run','bunch','intensity_e10']],on=['ntof_run','bunch'],how='left')
    W,Q,M,dt=legs(d,''); Wc,Qc,Mc,_=legs(d,'c_'); d['m2']=M.any(1); d['c2']=Mc.any(1); d['na']=M.sum(1); d['w']=W.any(1);d['p']=Q.any(1); d['ded']=d.intensity_e10>600; d['tb']=np.digitize(d.t_ns/1e6,TB)-1
    tw=np.column_stack([d[f'tw_{a}'].values for a in'ABCD']); first=M.argmax(1); d['tr']=np.where(d.m2,tw[np.arange(len(d)),first],np.nan)
    g=d.groupby(['ded','tb']).agg(n=('m2','size'),m2=('m2','sum'),c2=('c2','sum'),m1=('matched','sum'),w=('w','sum'),p=('p','sum'),na2=('na',lambda x:(x>1).sum())).reset_index(); g['run']=run; TT.append(g)
    s=dict(run=run,subrun=sub,n=len(d),m1=d.matched.mean(),m2=d.m2.mean(),c2=d.c2.mean(),off=np.nanmedian(d.tr),w68=np.nanpercentile(d.tr,84)/2-np.nanpercentile(d.tr,16)/2)
    for i,a in enumerate('ABCD'):
        x=dt[M[:,i],i]
        if len(x)<5: print('NO MATCH',run,sub,a,W[:,i].sum(),Q[:,i].sum(),np.nanmedian(dt[W[:,i]&Q[:,i],i]) if (W[:,i]&Q[:,i]).any() else None); continue
        s['tof_'+a]=np.median(x); s['tw_'+a]=(np.percentile(x,84)-np.percentile(x,16))/2
    SS.append(s)
    b=d.groupby(['ntof_run','bunch']).agg(n=('m2','size'),m2=('m2','sum'),m1=('matched','sum'),E=('intensity_e10','first')).reset_index(); b['run']=run;b['subrun']=sub; BB.append(b)
    u=d[~d.m2]; UU.append(u.assign(run=run,subrun=sub))
T=pd.concat(TT).groupby(['ded','tb'])[['n','m2','c2','m1','w','p','na2']].sum(); T.to_csv('match3_t.csv'); S=pd.DataFrame(SS); S.to_csv('match3_seg.csv',index=False); B=pd.concat(BB); B.to_parquet('match3_bunch.parquet'); U=pd.concat(UU); U.to_parquet('unm2.parquet')
pd.set_option('display.width',250); print(T.div(T.n,axis=0).assign(n=T.n).round(5).to_string()); x=T.sum(); print(x/x.n,x.n)
print(S.describe().T.round(4).to_string()); print(S.sort_values('m2').head(8).round(4).to_string())
B['f']=B.m2/B.n; q=B[B.n>=20]; print('bunch f quantiles',q.f.quantile([0,1e-4,1e-3,.01,.5]).values,'<0.9:',(q.f<.9).sum()); print(q.sort_values('f').head(15).to_string())
