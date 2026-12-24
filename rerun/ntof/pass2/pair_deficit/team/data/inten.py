"""inten.py -- capture-pair fraction: f(t, intensity) = fb*(1-xc(t)) + fc*xc(t) + k*Rtrk_true(t, intensity); bunch classes by number of DREAM triggers at 40-75 ms (flash recorded)"""
from lib import *; import glob,re
from scipy.optimize import curve_fit
E=np.array([12,13,14,15,16,18,20,22.5,25,30,35,40,50,60,74.]); mid=.5*(E[1:]+E[:-1])
P=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/trigtime/trigtime_run_*.parquet')):
    m=re.search(r'trigtime_(run_\d+)_(.*)\.parquet',f); 
    if m[1] in PRE: continue
    d=pd.read_parquet(f)
    if not len(d): continue
    q=d[d.bunch>0][['eventId','bunch','t_dream_ns']].dropna(); q['ms']=q.t_dream_ns/1e6; q['nl']=(q.ms>40).groupby(q.bunch).transform('sum'); q=q.sort_values(['bunch','ms'],kind='stable'); q['nx']=q.groupby('bunch').ms.shift(-1); q['run'],q['subrun']=m[1],m[2]; P.append(q)
T=pd.concat(P,ignore_index=True); del P; T['run']=T.run.astype('category'); T['subrun']=T.subrun.astype('category'); T['nx']=T.nx.where(T.nx<=74.9,np.inf)
nb=T.drop_duplicates(['run','subrun','bunch']).nl; print('late trig per bunch quantiles',nb.quantile([0,.05,.1,.25,.5,.75,.9,.95,1]).tolist()); print(np.histogram(nb,np.arange(0,40,2)))
cut=[4,13,18,60]; T['cl']=pd.cut(T.nl,cut,labels=False)
for a in 'AC':
    t=pd.read_parquet(f'g{a}.parquet',columns=['run','subrun','event_id','ms','n','ev']).drop_duplicates('ev')
    t=t.merge(T[['run','subrun','eventId','cl']].rename(columns={'eventId':'event_id'}).astype({'run':str,'subrun':str}),on=['run','subrun','event_id'],how='left') if 0 else t.assign(run=t.run.astype(str),subrun=t.subrun.astype(str)).merge(T[['run','subrun','eventId','cl']].rename(columns={'eventId':'event_id'}).assign(run=lambda x:x.run.astype(str),subrun=lambda x:x.subrun.astype(str)),on=['run','subrun','event_id'],how='left')
    X=[]
    for c in range(3):
        q=T[T.cl==c]; s=q.ms.to_numpy()+.22; en=np.minimum(q.nx.to_numpy(),74.9); ok=en>s; L=np.array([(np.minimum(en[ok],x)-np.minimum(s[ok],x)).sum() for x in E]); nx=q.nx.to_numpy(); R=np.histogram(nx[nx>s],E)[0]/np.diff(L)
        nt=np.histogram(q.ms,E)[0]; g=t[t.cl==c]; n1=np.histogram(g.ms,E)[0]; n2=np.histogram(g.ms[g.n>=2],E)[0]
        for i in range(len(mid)): X.append(dict(cl=c,lo=E[i],R=R[i],Rt=R[i]*n1[i]/nt[i],n1=n1[i],n2=n2[i]))
    X=pd.DataFrame(X); C=pd.read_csv('cap.csv')
    # capture share of tracked singles per time bin (class independent): from pooled classes
    pool=X.groupby('lo').apply(lambda g:pd.Series(dict(y=np.average(g.Rt/g.R,weights=g.n1),R=np.average(g.R,weights=g.n1))),include_groups=False); yb=pool.y[pool.index>=35].mean()
    B=((pool.R-.025)[pool.index>=40]/np.exp(-(mid[E[:-1]>=40]-25)/29.14)).mean(); bs=B*np.exp(-(mid-25)/29.14)+.025; xc=1-yb*bs/(pool.y*pool.R).to_numpy(); xc=np.clip(xc,0,1); xc[E[:-1]>=35]=0
    X['xc']=np.tile(xc,3); X['f']=100*X.n2/X.n1; X['fe']=100*np.sqrt(np.maximum(X.n2,1))/X.n1
    print(a); print(X.pivot(index='lo',columns='cl',values=['R','f','fe']).round(3).assign(xc=xc.round(3)).to_string())
    for lab,m,free in (('all >=12',X.lo>=12,1),('>=14',X.lo>=14,1),('>=16',X.lo>=16,1),('>=25 no capture',X.lo>=25,0)):
        x=X[m]; M=np.c_[1-x.xc,x.xc,x.Rt] if free else np.c_[np.ones(len(x)),x.Rt]; W=1/x.fe**2; V=np.linalg.inv(M.T@(M*W.to_numpy()[:,None])); b=V@M.T@(W*x.f); chi=(((x.f-M@b)**2)*W).sum()
        print(f'  {lab:16s}',' '.join(f'{n}={v:.3f}+-{s:.3f}' for n,v,s in zip(['f_beta','f_cap','k[%/kHz trk]'] if free else ['f','k'],b,np.sqrt(np.diag(V)))),f'chi2 {chi:.1f}/{len(x)-len(b)}')
    X.to_csv(f'inten_{a}.csv',index=False)
