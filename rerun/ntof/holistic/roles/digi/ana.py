"""ana.py -- second-track fraction of digitised 12B at the final edges.  Frozen count: >= 2 good tracks whose x and y views each lie within 8 mm of a true electron.  Check: plain count on overlay triggers without any candidate.
-> sim_fraction.csv, sim_events_{arm}.parquet (one row per event), sim_legs_{arm}.parquet"""
from dgc import *; import glob
def load(a):
    f=O+f'sim_events_{a}.parquet'; fs=sorted(glob.glob(O+f'out/{a}_*.parquet')); done=None
    if os.path.exists(f):
        done=pd.read_parquet(f); have=set(done.batch); L0=pd.read_parquet(O+f'sim_legs_{a}.parquet')
        if len(have)==len(fs): return done,L0
    else: have=set(); L0=None
    x=pd.read_parquet(O+f'steps_{a}.parquet',columns=['key','trackID','u','v','w']); k=x.key.to_numpy(); sv=x[['trackID','u','v','w']].to_numpy(); del x; E=[];L=[]
    for fp in fs:
        if fp in have: continue
        for q in pd.read_parquet(fp).itertuples():
            i,j=np.searchsorted(k,[q.key,q.key+1]); s=sv[i:j]; ids=np.unique(s[:,0]); g=good(q.cand); n=0; real=[]
            for m,(X,Y) in enumerate(g):
                rx=abs(199.4-X['p0']+X['tan_theta']*(s[:,3]-35.1)-s[:,1]); ry=abs(Y['p0']-199.4-Y['tan_theta']*(s[:,3]-35.1)-s[:,2]); mx=min((np.quantile(rx[s[:,0]==t],.3),t) for t in ids); my=min((np.quantile(ry[s[:,0]==t],.3),t) for t in ids); r=mx[0]<8 and my[0]<8
                L.append(dict(key=q.key,trk=m,real=r,mx=mx[1],my=my[1],x0=X['p0'],y0=Y['p0'],tx=X['tan_theta'],ty=Y['tan_theta'],q=X['q_sum']+Y['q_sum'],cx=json.dumps(X),cy=json.dumps(Y))); n+=r; real.append((mx[1],my[1]) if r else None)
            z=[r for r in real if r]; E.append(dict(key=q.key,kind=q.kind,ov=q.ov,n=len(g),nr=n,ne=len({r for z_ in z for r in z_}),batch=fp))
    E,L=pd.DataFrame(E),pd.DataFrame(L)
    if done is not None: E,L=pd.concat([done,E],ignore_index=True),pd.concat([L0,L],ignore_index=True)
    E.to_parquet(f); L.to_parquet(O+f'sim_legs_{a}.parquet'); return E,L
def frac(E,N,one,two):
    """weighted second-track fraction [%], its error, per-stratum parts"""
    T=sum(N.values()); P={k:(one[E.kind==k].mean(),two[E.kind==k].mean(),(E.kind==k).sum(),two[E.kind==k].sum()) for k in N}; den=sum(N[k]/T*P[k][0] for k in N); part={k:100*N[k]/T*P[k][1]/den for k in N}; v=0
    for k in N: n,c=P[k][2:]; p=(c+.5)/(n+1) if c==0 else c/n; v+=(100*N[k]/T/den)**2*p*(1-p)/n*(1-n/N[k] if k in('pair','near','lone_r') and 0 else 1)
    return sum(part.values()),v**.5,part,den,P
if __name__=='__main__':
    R=[]
    for a in 'AC':
        E,L=load(a); N=pd.read_parquet(O+f'truth_{a}.parquet').kind.value_counts().to_dict(); nc=pd.read_csv(O+f'overlay_{a}.csv').set_index('eid').ncand; E['clean']=E.ov.map(nc)==0
        for lab,d,o,t in (('FROZEN: matched views',E,E.nr>=1,E.nr>=2),('plain count, clean triggers',E[E.clean],None,None),('plain count, all triggers',E,E.n>=1,E.n>=2),('two different electrons',E,E.nr>=1,(E.nr>=2)&(E["ne"]>=2))):
            if o is None: o,t=d.n>=1,d.n>=2
            f,e,p,den,P=frac(d,N,o,t); R.append(dict(arm=a,count=lab,events=len(d),frac=f,err=e,eff1=den,**{f'p_{k}':v for k,v in p.items()},**{f'n_{k}':P[k][3] for k in P},**{f'N_{k}':P[k][2] for k in P}))
        t=E[(E.nr>=2)].ov.value_counts(); print(a,'events',len(E),'max second tracks from one overlay trigger',t.head(4).to_dict(),'different triggers used',E.ov.nunique())
    R=pd.DataFrame(R); print(R.round(4).T.to_string()); R.to_csv(O+'sim_fraction.csv',index=False)
