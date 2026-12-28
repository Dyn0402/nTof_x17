"""like2.py -- like.py with a charge cut fixed on the 3He control (above its 15 % quantile, below its 98 %; same view), and tests: scrambled (tan shuffled against place), gain of the band over a flat distribution. A, C and both; -> like2.csv, scan_<arm><view>.npy"""
from like import *
def flat(v,t): return len(v)*np.log(2*(HI-LO))
R=[]; rng=np.random.default_rng(4); SC_={}
for arm in 'AC':
    c=prep(pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'/media/ucla/work/ntof_pass2/stage2/run_79/stat090_0000/{arm}/*_{arm}.parquet'))]),arm); b=prep(pd.concat([pd.read_parquet(f) for f in glob.glob(f'outg/*_{arm}.parquet')]),arm); tr=TR[f'mx17_{arm}']; g2=lambda a,vw:(tr.local_to_global(np.array([0.]),np.array([a]),np.array([0.]))[0][1] if vw=='y' else tr.local_to_global(np.array([a]),np.array([0.]),np.array([0.]))[0][0])
    for vw in 'yx':
        s=sel(c,vw)[vw+'_q_sum']; lo,hi=s.quantile([.15,.98]); cut=lambda d:d[(d[vw+'_q_sum']>lo)&(d[vw+'_q_sum']<hi)]; v,t=dat(cut(b),vw); V,T=dat(cut(c),vw); o=scan(v,t); np.save(f'scan_{arm}{vw}.npy',np.stack([[g2(x,vw) for x in GR],o])); q=summ(o); f=lambda q:dict(best=g2(q[0],vw),med=g2(q[3],vw),lo68=g2(q[2],vw),hi68=g2(q[4],vw),lo95=g2(q[1],vw),hi95=g2(q[5],vw))
        z=[flat(v,t)-scan(v,rng.permutation(t),GR[::4]).min() for _ in range(12)]; R.append(dict(arm=arm,view=vw,sample='B4C',n=len(v),qlo=lo,gain=flat(v,t)-o.min(),scramble_max=max(z),scramble_mean=np.mean(z),**f(q)))
        for sh in ((0,0,-215) if vw=='y' else (0,0)):
            i=rng.choice(np.where(np.abs(V+sh)<172)[0],len(v),replace=False); o=scan(V[i]+sh,T[i]); R.append(dict(arm=arm,view=vw,sample=f'3He shift {sh}',n=len(v),gain=flat(v,t)-o.min(),**f(summ(o))))
R=pd.DataFrame(R); R.to_csv('like2.csv',index=False); print(R.round(1).to_string())
for vw in 'yx':
    a,b=(np.load(f'scan_{k}{vw}.npy') for k in 'AC'); g=np.sort(a[0]) if a[0][0]<a[0][-1] else np.sort(a[0]); f=lambda s:np.interp(g,*(s if s[0][0]<s[0][-1] else s[:,::-1])); o=f(a)+f(b); print(vw,'A+C',np.round(summ(o,g),1),'dlnL at y=-45,-100,-260' if vw=='y' else 'x=-9,-25,-36',[round(float(np.interp(p,g,o)-o.min()),2) for p in ((-15,-45,-100,-150,-260) if vw=='y' else (-9,-25,-36))])
