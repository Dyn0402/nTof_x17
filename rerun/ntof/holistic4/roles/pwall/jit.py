"""jit.py -- is the time tail a jitter of the stored flash time per bunch and tree? For 6 sub-runs: wall-plastic time of the same bunch and arm (from ALL pairs >= 2 ms with wall > 40 mV) as the correction; then the late pairs. Also the same with raw differences. -> jit.csv"""
import glob,numpy as np,pandas as pd,scint_cal as SC
H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; fs=sorted(f for f in glob.glob(H+'run_*.parquet') if 'bunches' not in f)[2::6]; R=[]; B=[]
for f in fs:
    b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=pd.read_parquet(f); d=d[d.bunch.isin(b.bunch)&(d.t_ns>1.5e6)]; d['k']=(d.bunch-d.bunch.min()).astype('f8')*1e8+d.t_ns
    for a in range(4):
        A='ABCD'[a]; p=d[(d.det==a+4)&(d.mV>60)].copy(); p['E']=np.where(p.detn==1,SC.plastic_MeV(p.mV,A+'1')[0],SC.plastic_MeV(p.mV,A+'2')[0]); w=d[d.det==a]; L=[]
        for e in range(1,9):
            u=w[(w.detn==e)&(w.mV>12)].sort_values('k'); kk,mv=u.k.to_numpy(),u.mV.to_numpy(); x=p.k.to_numpy(); j=np.clip(np.searchsorted(kk,x),1,len(kk)-1); j=np.where(np.abs(kk[j]-x)<np.abs(kk[j-1]-x),j,j-1); dt=kk[j]-x; m=np.abs(dt)<50; L.append(pd.DataFrame(dict(e=e,bar=p.detn.to_numpy()[m],bunch=p.bunch.to_numpy()[m],t=p.t_ns.to_numpy()[m]/1e6,E=p.E.to_numpy()[m],dt=dt[m],mv=mv[j][m],id=np.flatnonzero(m))))
        L=pd.concat(L); s=L[(L.mv>20)&(L.E>2)]; off=s.groupby(['e','bar']).dt.median().rename('o'); L=L.join(off,on=['e','bar']); L['x']=L.dt-L.o
        ea=L[(L.mv>20)&(L.E>2)&(L.t<20)&(L.x.abs()<45)]; bo=ea.groupby('bunch').x.agg(['median','size']); bo=bo[bo['size']>=8]['median'].rename('bo'); L=L.join(bo,on='bunch'); l=L[(L.t>=45)&(L.E>=3)&(L.E<9)&L.bo.notna()]
        q=lambda z:np.subtract(*np.percentile(z,[84,16]))/2
        R.append(dict(f=f[-32:-8],arm=A,n=len(l),bunch_jitter=q(bo),raw=q(l.x),corr=q(l.x-l.bo),out12_raw=(l.x.abs()>12).mean(),out12_corr=((l.x-l.bo).abs()>12).mean(),out8_corr=((l.x-l.bo).abs()>8).mean())); B.append(bo.reset_index().assign(f=f[-32:-8],arm=A))
R=pd.DataFrame(R); R.to_csv('jit.csv',index=False); pd.concat(B).to_csv('jit_bunch.csv',index=False); print(R.round(3).to_string()); print(R.groupby('arm')[['bunch_jitter','raw','corr','out12_raw','out12_corr']].mean().round(3))
