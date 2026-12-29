"""jit2.py -- as jit.py, but with one flash-time offset per bunch and CHANNEL (8 wall ends, 2 bars), alternating medians of the early pairs (< 20 ms). -> jit2.csv"""
import glob,numpy as np,pandas as pd,scint_cal as SC
H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; fs=sorted(f for f in glob.glob(H+'run_*.parquet') if 'bunches' not in f)[2::6]; R=[]; B=[]
for f in fs:
    b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=pd.read_parquet(f); d=d[d.bunch.isin(b.bunch)&(d.t_ns>1.5e6)]; d['k']=(d.bunch-d.bunch.min()).astype('f8')*1e8+d.t_ns
    for a in range(4):
        A='ABCD'[a]; p=d[(d.det==a+4)&(d.mV>60)].copy(); p['E']=np.where(p.detn==1,SC.plastic_MeV(p.mV,A+'1')[0],SC.plastic_MeV(p.mV,A+'2')[0]); w=d[d.det==a]; L=[]
        for e in range(1,9):
            u=w[(w.detn==e)&(w.mV>12)].sort_values('k'); kk,mv=u.k.to_numpy(),u.mV.to_numpy(); x=p.k.to_numpy(); j=np.clip(np.searchsorted(kk,x),1,len(kk)-1); j=np.where(np.abs(kk[j]-x)<np.abs(kk[j-1]-x),j,j-1); dt=kk[j]-x; m=np.abs(dt)<50; L.append(pd.DataFrame(dict(e=e,bar=p.detn.to_numpy()[m],bunch=p.bunch.to_numpy()[m],t=p.t_ns.to_numpy()[m]/1e6,E=p.E.to_numpy()[m],dt=dt[m],mv=mv[j][m],id=np.flatnonzero(m))))
        L=pd.concat(L); s=L[(L.mv>20)&(L.E>2)]; off=s.groupby(['e','bar']).dt.median().rename('o'); L=L.join(off,on=['e','bar']); L['x']=L.dt-L.o
        ea=L[(L.mv>15)&(L.E>1.5)&(L.t<30)&(L.x.abs()<45)].copy(); bi=ea.bunch-ea.bunch.min(); nb=int(L.bunch.max()-ea.bunch.min()+1); JE=np.zeros((nb,9)); JB=np.zeros((nb,3)); NE=np.zeros((nb,9)); np.add.at(NE,(bi.to_numpy(),ea.e.to_numpy()),1); NB_=np.zeros((nb,3)); np.add.at(NB_,(bi.to_numpy(),ea.bar.to_numpy()),1); i,e_,b_,x=bi.to_numpy(),ea.e.to_numpy(),ea.bar.to_numpy(),ea.x.to_numpy()
        for _ in range(8):
            z=pd.Series(x+JB[i,b_]).groupby([i,e_]).median(); JE[z.index.get_level_values(0),z.index.get_level_values(1)]=z.values
            z=pd.Series(JE[i,e_]-x).groupby([i,b_]).median(); JB[z.index.get_level_values(0),z.index.get_level_values(1)]=z.values
        bi=(L.bunch-ea.bunch.min()).to_numpy().clip(0); L['bo']=np.where((NE[bi,L.e]>=4)&(NB_[bi,L.bar]>=4),JE[bi,L.e]-JB[bi,L.bar],np.nan); bo=pd.Series(JE[NE>=4],name='bo'); l=L[(L.t>=45)&(L.E>=3)&(L.E<9)&L.bo.notna()]
        S_=globals().setdefault("SV",[]); S_.append(l[["dt","x","bo"]].assign(arm=A))
        q=lambda z:np.subtract(*np.percentile(z,[84,16]))/2
        R.append(dict(f=f[-32:-8],arm=A,n=len(l),bunch_jitter=q(bo),raw=q(l.x),corr=q(l.x-l.bo),out12_raw=(l.x.abs()>12).mean(),out12_corr=((l.x-l.bo).abs()>12).mean(),out8_corr=((l.x-l.bo).abs()>8).mean())); B.append(bo.reset_index().assign(f=f[-32:-8],arm=A))
pd.concat(SV).to_parquet("jit2_ev.parquet"); R=pd.DataFrame(R); R.to_csv('jit2.csv',index=False); pd.concat(B).to_csv('jit2_bunch.csv',index=False); print(R.round(3).to_string()); print(R.groupby('arm')[['bunch_jitter','raw','corr','out12_raw','out12_corr']].mean().round(3))
