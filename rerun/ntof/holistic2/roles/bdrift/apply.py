"""apply.py -- filter over whole runs with the frozen parameters -> cache/state.parquet: per burst v (x-pointing scale) without the bunch's own data, sd, age, probability of a jump since the previous bunch; recharges.csv."""
import json,numpy as np,pandas as pd,hmm
hmm.prep(); P=json.load(open('hmm_params.json')); v=np.array(P['v']); out=[]; rc=[]
for r in sorted({k[0] for k in hmm.BG}):
    R=hmm.run1(int(r),P)
    if R is None: continue
    z,b=R['z'],R['b']; m=(z*v).sum(1); sd=np.sqrt(np.maximum((z*v*v).sum(1)-m*m,0)); a=(z*np.minimum(hmm.A,600)).sum(1); g=R['g']; ag=(g*hmm.A).sum(1); mg=(g*v).sum(1)
    # posterior jump: filtered state before -> smoothed after; count a recharge when the smoothed velocity rises by > 6 um/ns within 3 bursts
    o=b[['run','sub','bunch','ntof_run','t','pi']].copy(); o['v']=m; o['v_sd']=sd; o['age']=a; o['v_own']=mg; o['Ileak']=R['I']; o['dip']=R['nd']
    j=np.r_[False,mg[1:]-mg[:-1]>4]; o['jump']=j; lt=np.full(len(o),np.nan); t=o.t.to_numpy(); k=np.where(j)[0]; k=k[np.r_[True,np.diff(t[k])>15]] if len(k) else k; i=np.searchsorted(k,np.arange(len(o)),'right')-1; ok=i>=0; lt[ok]=t[k[i[ok]]]; o['since']=t-lt; out.append(o)
    for q in k: rc.append((r,b['sub'].iloc[q],t[q],mg[q-1],mg[q],o.dip.iloc[max(q-3,0):q+4].sum()))
O=pd.concat(out,ignore_index=True); O.to_parquet('cache/state.parquet'); C=pd.DataFrame(rc,columns='run sub t v_before v_after dips'.split()); C.to_csv('recharges.csv',index=False)
print(len(O),'recharges',len(C),'with an HV dip',(C.dips>0).sum(),'dips total',O.dip.sum()); print(C[['v_before','v_after']].describe().round(1)); h=O.groupby('run').size(); print(np.histogram(O.v,[0,3,5,7,9,12,15,18,22,26,30,40]),'mean sd',O.groupby(pd.cut(O.v,[0,5,9,12,15,18,22,26,30,40])).v_sd.mean().round(2).to_dict())
q=C[C.run.between(84,132)]; print('intervals 84-132 min',(q.t.diff()/60).quantile([.1,.25,.5,.75,.9]).round(1).tolist()); q=C[C.run>=139]; print('139+',(q.t.diff()/60).quantile([.1,.25,.5,.75,.9]).round(1).tolist())
print('v_after hist',np.histogram(C.v_after,range(0,40,3)))
