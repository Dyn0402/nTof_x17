"""pca.py -- principal pattern of the event-to-event residual (|tan|<.2, peak>300, unsaturated), and its relation to ln(qy/qx)"""
from resana import *; np.set_printoptions(linewidth=200,precision=1,suppress=True)
for a in 'CA':
    P,D,R=load(a); X=P[P.plane=='x'].set_index(['tag','event_id'])
    for p in 'yx':
        k=((P.plane==p)&(P['sat']==0)&(P.peak>300)&(abs(P.tan)<.2)).to_numpy(); q=P[k].reset_index(drop=True); Z=align(R[k]/q.peak.to_numpy()[:,None,None],q.t0.to_numpy())[:,3:14,:13]; Z=np.clip(np.nan_to_num(Z),-.6,.6); V=Z.reshape(len(Z),-1); V=V-V.mean(0); U,S,W=np.linalg.svd(V,full_matrices=False); f=S**2/(S**2).sum(); print(f'\n{a}{p} n={len(q)} variance per event {100*np.sqrt((V**2).mean()):.2f} % ; share of first 6 patterns',(100*f[:6]).round(1))
        for i in range(2 if p=='y' else 1): print(f' pattern {i+1} x its rms [% of peak]'); print(100*(W[i]*S[i]/np.sqrt(len(q))).reshape(11,13))
        y=P[P.plane=='y'].set_index(['tag','event_id']); idx=pd.MultiIndex.from_frame(q[['tag','event_id']]); lq=np.log(y.q.reindex(idx).to_numpy()/X.q.reindex(idx).to_numpy()); print(' corr of patterns 1-4 with ln(qy/qx):',[round(pd.Series(U[:,i]).corr(pd.Series(lq),method='spearman'),2) for i in range(4)],'with p0 offset',[round(pd.Series(U[:,i]).corr(q.off,method='spearman'),2) for i in range(4)])
