"""freepred.py -- bunch-by-bunch prediction: emulated triggers (scint's edges) through the DREAM busy model running FREE (the model accepts for itself, only the flash is given), against the recorded triggers. -> freepred.csv. Also arm shares of the zero-hit triggers -> zero_arm.csv"""
import glob,os,numpy as np,pandas as pd
from busy import busy,times,H0
from livetime import nbuf,addzero
PTb=np.array([[119.1,120.1],[142.3,141.2],[160.4,158.9],[135.4,137.9]]); WTg=np.array([[27.6,29.3,28.5,30.4],[36.8,36.7,37.3,36.9],[39.1,39.6,37.3,45.],[39.7,41.4,44.4,38.2]])
T=[(1.05,2),(2,4),(4,8),(8,12),(12,16),(16,25),(25,40),(40,74),(1.05,74)]; R=[]; ZA=[]
for f in sorted(glob.glob('cand/*.parquet')):
    n=os.path.basename(f)[:-8]; run='_'.join(n.split('_')[:2]); C=pd.read_parquet(f); E=pd.read_parquet(H0+f'match/slimev/{n}_events.parquet'); B=pd.read_parquet(f'pulses/{n}.bunches.parquet'); E['zero']=0; E=addzero(E,n); E=E[E.bunch.isin(B.bunch)]
    a=C.arm.to_numpy(); g=C.g.to_numpy().astype(int); off=times(n); ok=(C.w>=WTg[a,g])&(((C.p1>=PTb[a,0])&C.dt1.between(-22,26))|((C.p2>=PTb[a,1])&C.dt2.between(-22,26))); S=C[ok]; k=S.bunch.to_numpy()*1e9+S.t.to_numpy()-off[a[ok]]; o=np.argsort(k); k=k[o]; ar=a[ok][o]; m=np.r_[True,np.diff(k)>60]; k=k[m]; ar=ar[m]
    # the pulse list starts at 0.9 ms; DREAM is gated until ~1 ms after the flash
    k=k[(k%1e9)>1.0e6]; acc=~busy(k,np.zeros(1),free=1,nbuf=nbuf(run)); t=(k%1e9)/1e6; kb=(k//1e9).astype(int); td=E.t_pred_ns.to_numpy()/1e6; db=E.bunch.to_numpy()
    for lo,hi in T:
        x=pd.Series(kb[acc&(t>=lo)&(t<hi)]).value_counts().reindex(B.bunch,fill_value=0).to_numpy(); y=pd.Series(db[(td>=lo)&(td<hi)]).value_counts().reindex(B.bunch,fill_value=0).to_numpy(); e=pd.Series(kb[(t>=lo)&(t<hi)]).value_counts().reindex(B.bunch,fill_value=0).to_numpy()
        R.append(pd.DataFrame(dict(run=run,ntof=n[-6:],bunch=B.bunch.to_numpy(),ppp=B.intensity_e10.to_numpy(),lo=lo,hi=hi,true=e,pred=x,rec=y)))
    z=E[E.zero==1]; q=z.bunch.to_numpy()*1e9+z.t_pred_ns.to_numpy(); al=np.sort(k)
    if len(q)and len(k)>1: 
        j=np.clip(np.searchsorted(S.bunch.to_numpy()[o]*1e9+S.t.to_numpy()[o]-off[a[ok]][o],q-60),0,len(o)-1); kk=(S.bunch.to_numpy()*1e9+S.t.to_numpy()-off[a[ok]])[o]; h=abs(kk[j]-q)<60; ZA.append(pd.DataFrame(dict(run=run,t=z.t_pred_ns.to_numpy()[h]/1e6,arm=a[ok][o][j[h]])))
    kr=k; 
R=pd.concat(R); R.to_csv('freepred.csv',index=False); g=R.groupby(['lo','hi'],sort=False).agg(n=('rec','size'),true=('true','mean'),pred=('pred','mean'),rec=('rec','mean')); g['ratio']=g.pred/g.rec; g['rms(rec-pred)']=R.assign(d=R.rec-R.pred).groupby(['lo','hi'],sort=False).d.std(); g['corr']=R.groupby(['lo','hi'],sort=False)[['pred','rec']].apply(lambda d:np.corrcoef(d.pred,d.rec)[0,1]); print(g.round(3).to_string())
x=R[(R.lo==1.05)&(R.hi==74)]; print('per run pred/rec',(x.groupby('run').pred.sum()/x.groupby('run').rec.sum()).round(3).to_dict()); print('exact +-3',(abs(x.pred-x.rec)<=3).mean())
Z=pd.concat(ZA); Z.to_csv('zero_arm.csv',index=False); print(Z.groupby(np.digitize(Z.t,[25,30,40,55])).arm.value_counts(normalize=True).unstack().round(3)); print(len(Z))
