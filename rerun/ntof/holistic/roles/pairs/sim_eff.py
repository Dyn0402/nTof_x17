from lib import *; import json; from sim_pred import W,st,T
S=pd.read_parquet(W+'steps.parquet',columns=['eventID','trackID','armID','u','v','w','edep','file','ke','kind']); S['eventID']=(S.file.str[-3:].astype(int)*10**6+S.eventID.to_numpy())*4+S.armID; S=S.sort_values('eventID'); idx=S.eventID.to_numpy(); sv=S[['trackID','u','v','w','edep','ke']].to_numpy()
flow=pd.read_csv('/media/ucla/work/ntof_pass2/pair5/team/data/flow.csv'); print(flow.round(3).to_string())
for a in 'AC':
    R=pd.read_parquet(W+f'b12_{a}.parquet',columns=['eventID','file','cand']); cnt={}; one={}; N=R.file.value_counts(); rows=[]
    for eid,k,js in R.itertuples(index=False):
        i,j=np.searchsorted(idx,[eid,eid+1]); s=sv[i:j]; ids=np.unique(s[:,0]); by={}
        for c in json.loads(js) if isinstance(js,str) else []:
            if c.get('track_id',-1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
        lv=[set() for _ in range(3)]
        for d in by.values():
            if len(d)<2: continue
            x,y=d['x'],d['y']; u=199.4-x['p0']+x['tan_theta']*(s[:,3]-35.1); v=y['p0']-199.4-y['tan_theta']*(s[:,3]-35.1); dd=np.maximum(abs(u-s[:,1]),abs(v-s[:,2])); best=min(((np.quantile(dd[s[:,0]==t],.3),t) for t in ids)); 
            if best[0]>=10: continue
            lv[0].add(best[1]); g=x['track_gated'] and y['track_gated']
            if g: lv[1].add(best[1])
            if g and abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5: lv[2].add(best[1])
        if k=='pair':
            for t in ids:
                m=s[:,0]==t; q=s[m]
                if np.ptp(q[:,3])>=20: rows.append(dict(ke=q[:,5].max(),edep=q[:,4].sum(),found=t in lv[2],foundany=t in lv[0],prim=q[:,5].max()==s[:,5].max(),wmin=q[:,3].min(),width=max(np.ptp(q[:,1]),np.ptp(q[:,2]))))
        for l in range(3): cnt[k,l]=cnt.get((k,l),0)+(len(lv[l])>=2); one[k,l]=one.get((k,l),0)+(len(lv[l])>=1)
    for l,n in enumerate(('any pairing','gated','gated |tan|<.5')):
        f=sum(st[k]/T*cnt.get((k,l),0)/N[k] for k in st)/sum(st[k]/T*one.get((k,l),0)/N[k] for k in st); print(a,n,{k:cnt[k,l] for k in st},'sim second fraction %.3f %%'%(100*f))
    r=pd.DataFrame(rows); print(r.groupby('prim')[['found','foundany','ke','edep','width']].agg(['mean','median']).round(3).to_string()); z=r[~r.prim]; print(z.groupby(pd.cut(z.ke,[0,.03,.05,.08,.12,.2,.4,1,3,13]),observed=True).agg(n=('ke','size'),found=('found','mean'),any=('foundany','mean'),edep=('edep','median'),width=('width','median')).round(2).to_string())
