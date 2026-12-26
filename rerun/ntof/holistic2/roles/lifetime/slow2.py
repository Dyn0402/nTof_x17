"""slow2.py -- lifetimes and spectra of the slow activities (windows without protons + beam-off runs) -> slow_fit.csv, slow_spec.npz
Model per window: run-group constant + sum A_k * index_k.  28Al: beam-off runs right after beam (the decay itself) and windows inside beam."""
from slow import *
t,q,span,W=load(); run=W['run']; tw=W['t']; g=gap(tw,t); r1=np.unique(run)
# known history: at least 25 min of recorded pulses or beam-off before the window: hist = time covered by reduced runs in the last 25 min
def cov(x,T=1500.):
    a=np.clip(span[None,:,0],x[:,None]-T,None); b=np.minimum(span[None,:,1],x[:,None]); return np.maximum(b-a,0).sum(1)/T
cv=cov(tw); on=W['on']; ok=(cv>.8)&(W['nt']<=12); print('windows',len(tw),'known history',ok.sum(),'inside beam runs',(ok&on).sum())
i8,i16,i28=[index(tw,t,q,x) for x in(T8,T16,T28)]; np.savez('slow_idx.npz',i8=i8,i16=i16,i28=i28,gap=g,ok=ok,on=on,run=run,tw=tw)
YS={'walls 0.11-3 MeV':W['SW'].sum((1,2)),'walls 0.3-3 MeV':W['SW'][:,:,3:].sum((1,2)),'plastic 0.6-13 MeV':W['SP'][:,:,:12].sum((1,2)),'plastic 1-4.5 MeV':W['SP'][:,:,2:9].sum((1,2)),'plastic 2-4.5 MeV':W['SP'][:,:,5:9].sum((1,2)),'plastic 3-8 MeV':W['SP'][:,:,7:11].sum((1,2)),'plastic > 4.5 MeV':W['SP'][:,:,9:].sum((1,2)),'triggers':W['nt'],'triggers >= 5 MeV':W['nh']}
s=ok; u,G=np.unique(run[s],return_inverse=True); cnt=np.bincount(G); G=np.where(cnt[G]>=30,G,len(u)); G=np.unique(G,return_inverse=True)[1]; Cx=lambda *a:np.stack(a,1)
rows=[]
for nm,y in YS.items():
    y=y[s]; b,e,dv,c,_=poisg(y,G,Cx(i8[s],i16[s],i28[s])); row=dict(rate=nm,A8=b[-3],e8=e[-3],A16=b[-2],e16=e[-2],A28=b[-1],e28=e[-1],chi2=c,n8=b[-3]*T8,en8=e[-3]*T8,n16=b[-2]*T16,en16=e[-2]*T16,n28=b[-1]*T28,en28=e[-1]*T28)
    IX={} if not rows else IX
    for k,(lab,gr) in enumerate((('T28',np.geomspace(90,420,13)),('T16',np.geomspace(2.5,45,13)),('T8',np.geomspace(.35,5,11)))):
        dev=[]
        for tau in gr:
            if tau not in IX: IX[tau]=index(tw[s],t,q,tau)
            X=[i8[s],i16[s],i28[s]]; X[2-k]=IX[tau]; dev.append(poisg(y,G,np.stack(X,1))[2])
        dev=np.array(dev)/max(c,1); i=np.clip(dev.argmin(),2,len(gr)-3); p=np.polyfit(np.log(gr[i-2:i+3]),dev[i-2:i+3],2); row[lab]=np.exp(-p[1]/2/p[0]) if p[0]>0 else np.nan; row['e'+lab]=row[lab]/p[0]**.5 if p[0]>0 else np.nan; row['sig'+lab]=max(poisg(y,G,np.stack([x for j,x in enumerate((i8[s],i16[s],i28[s])) if j!=2-k],1))[2]/max(c,1)-dev.min(),0)**.5
    rows.append(row)
R=pd.DataFrame(rows); R.to_csv('slow_fit.csv',index=False); print(R.round(2).to_string())
sp={}
for nm,Y in(('P',W['SP'].sum(1)),('W',W['SW'].sum(1))): sp[nm]=np.array([[*poisg(Y[s][:,j],G,Cx(i8[s],i16[s],i28[s]))[:2]] for j in range(Y.shape[1])])[:,:,-3:]; print(nm,sp[nm].transpose(0,2,1).round(2).tolist())
np.savez('slow_spec.npz',P=sp['P'],W=sp['W'],EP=EP,EW=EW)
