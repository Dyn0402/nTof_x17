"""slow3.py -- the same activities from the END of the beam windows (60-79 ms): counts per bunch = group constant + a q + b q^2 (this pulse: 12B, captures) + sum A_k index_k(earlier pulses). -> slow3.csv"""
from slow import *
t,q,span,_W=load(); O=[]
for f in sorted(glob.glob('late/late_*.npz')):
    r=int(f[-10:-4]); z=np.load(f); p=np.load(f'sing/pulses_{r}.npz'); k=np.isfinite(z['li8']); 
    O.append(dict(run=np.full(k.sum(),r),t=z['t'][k],q=z['q'][k],LC=z['LC'][k],nL=z['nL'][k],nH=z['nH'][k],t0=np.full(k.sum(),0.)))
Z={k:np.concatenate([o[k] for o in O]) for k in O[0]}
# absolute time: late files hold t relative to the first good pulse of the run
st={}
for f in glob.glob('sing/pulses_*.npz'):
    p=np.load(f); k=p['q']>.05
    if k.any(): st[int(f[-10:-4])]=p['t'][k].min()
tw=None; tw=Z['t']+np.array([st[r] for r in Z['run']]); print('beam windows',len(tw),'check: a pulse at each window',np.mean(np.abs(tw-t[np.clip(np.searchsorted(t,tw-.01),0,len(t)-1)])<.02))
cv=np.zeros(len(tw)); a=np.clip(span[None,:,0],tw[:,None]-1500,None); b=np.minimum(span[None,:,1],tw[:,None]); cv=np.maximum(b-a,0).sum(1)/1500; Pl=Z['LC'][:,:4].sum(1); Wl=Z['LC'][:,4:].sum(1)
s=(cv>.8)&(Pl>10)&(Wl>5); s&=(Pl<Pl[s].mean()+8*Pl[s].std())&(Wl<Wl[s].mean()+8*Wl[s].std()); print('used',s.sum()); blk=(Z['run']*100+(Z['t']//1800).astype(int)); u,G=np.unique(blk[s],return_inverse=True)
T8,T16,T28=1.2100,10.286,194.33; IX={}; I=lambda tau:IX.setdefault(tau,index(tw,t,q,tau)[s]) ; Q=Z['q'][s]; rows=[]
def X(taus): return np.stack([Q,Q**2]+[I(x) for x in taus],1)
for nm,y,lv in(('plastic >= 50 mV, 60-79 ms',Pl[s],.019),('walls >= 15 mV, 60-79 ms',Wl[s],.019),*[(f'triggers 3.3-7.5 MeV, {a_}-{b_} ms',Z['nL'][s][:,j_],(b_-a_)/1e3) for j_,(a_,b_) in enumerate(((20,30),(30,45),(45,60),(60,79)))],('triggers 8.5-13 MeV, 30-79 ms',Z['nH'][s][:,1:].sum(1),.049)):
    b,e,dv,c,_=poisg(y,G,X((T8,T16,T28)),live=lv); row=dict(rate=nm,a=b[0],A8=b[2],e8=e[2],A16=b[3],e16=e[3],A28=b[4],e28=e[4],chi2=c)
    for k,(lab,gr) in enumerate((('T8',np.geomspace(.35,5,11)),('T16',np.geomspace(2.5,45,13)),('T28',np.geomspace(90,420,13)))):
        dev=[]
        for tau in gr: ts=[T8,T16,T28]; ts[k]=tau; dev.append(poisg(y,G,X(ts),live=lv)[2])
        dev=np.array(dev)/max(c,1); i=np.clip(dev.argmin(),2,len(gr)-3); p=np.polyfit(np.log(gr[i-2:i+3]),dev[i-2:i+3],2); row[lab]=np.exp(-p[1]/2/p[0]) if p[0]>0 else np.nan; row['e'+lab]=row[lab]/p[0]**.5 if p[0]>0 else np.nan
        ts=[T8,T16,T28]; ts.pop(k); row['sig'+lab]=max(poisg(y,G,X(ts),live=lv)[2]/max(c,1)-dev.min(),0)**.5
    rows.append(row)
R=pd.DataFrame(rows); R.to_csv('slow3.csv',index=False); print(R.round(2).T.to_string())
