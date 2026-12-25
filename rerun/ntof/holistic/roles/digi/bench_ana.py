"""bench_ana.py -- overlay bench: P(>= 2 good tracks) against separation, real / digitised, folded with the separation of the simulated FOUND pairs; errors by bootstrap over donors. Time with match's estimator; charge ratio."""
from dgc import *; sys.path[:0]=[P+'/holistic/pairs/r2',P+'/holistic/pairs']; os.chdir(P+'/holistic/pairs'); from data_t import tb_of; os.chdir(R)
B=np.array([0,12,24,40,80,120,200,400]); rng=np.random.default_rng(9)
def tb(js,ids,ft,a):
    X=[]
    for e,j,f in zip(ids,js,ft):
        for x,y in good(j):
            for p,c in (('x',x),('y',y)): X.append(dict(event_id=e,plane=p,t0=c['t0'],q_profile=c['q_profile'],track_id=c['track_id'],ftst=c['ftst'],p0=c['p0'],q=c['q_sum']))
    X=pd.DataFrame(X); t=tb_of(X,a); g=X.pivot_table(index=['event_id','track_id'],columns='plane',values=['p0','q'],aggfunc='first'); g.columns=[i+j for i,j in g.columns]; return t.merge(g.reset_index(),on=['event_id','track_id'])
def get(a,s,sc=1):
    r=pd.read_parquet(O+f'bench_{a}_{s}_s{sc:g}.parquet').reset_index(drop=True); G=[good(c) for c in r.cand]; r['n']=[len(g) for g in G]
    nr=lambda g,x,y:any(abs(t[0]['p0']-x)<4 and abs(t[1]['p0']-y)<4 for t in g); r['fa']=[nr(g,x,y) for g,x,y in zip(G,r.x0_a,r.y0_a)]; r['fb']=[nr(g,x,y) for g,x,y in zip(G,r.x0_b,r.y0_b)]; r['two']=r.n>=2; r['sep']=np.maximum(abs(r.x0_a-r.x0_b),abs(r.y0_a-r.y0_b)); r['b']=np.digitize(r.sep,B)-1; return r
def eff(r,w=None,c='two'):
    w=np.ones(len(r)) if w is None else w; k=np.bincount(r.b,w*r[c],7); n=np.bincount(r.b,w,7); return k/np.maximum(n,1e-9)
def boot(r,c='two',M=300):
    d=np.unique(np.r_[r.a,r.b_]) if 'b_' in r else None; ia,ib=[pd.Categorical(r[z],categories=d).codes for z in ('a','b_')]; O_=[]
    for _ in range(M): m=rng.poisson(1,len(d)); O_.append(eff(r,m[ia]*m[ib]*1.,c))
    return np.array(O_)
def getb(a,s,sc=1):
    r=pd.read_parquet(O+f'bench_{a}_{s}_s{sc:g}.parquet'); q=get(a,s,sc); q['b_']=r.b.to_numpy(); return q
def simsep(a):          # separation shares of the simulated found pairs (weights of the strata)
    E=pd.read_parquet(O+f'sim_events_{a}.parquet'); L=pd.read_parquet(O+f'sim_legs_{a}.parquet'); N=pd.read_parquet(O+f'truth_{a}.parquet').kind.value_counts(); n=E.kind.value_counts(); L=L[L.real&L.key.isin(E[E.nr>=2].key)].sort_values('q',ascending=False).groupby('key'); s=np.maximum(L.x0.agg(lambda x:abs(x.iloc[0]-x.iloc[1])),L.y0.agg(lambda x:abs(x.iloc[0]-x.iloc[1]))); r=L.q.agg(lambda x:x.iloc[1]/x.iloc[0]); w=E.set_index('key').kind.map(N/n).reindex(s.index); h=np.histogram(s,B,weights=w)[0]; return h/h.sum(),s,r,w
if __name__=='__main__':
    X=[];Y=[]
    for a in 'AC':
        f=simsep(a)[0]; print(a,'shares of simulated found pairs',f.round(3))
        for sc in (1,.5):
            S={}
            for s in ('real','digi','shared'):
                if not os.path.exists(O+f'bench_{a}_{s}_s{sc:g}.parquet'): continue
                r=getb(a,s,sc); S[s]=(r,eff(r),boot(r)); 
                for i in range(7): X.append(dict(arm=a,src=s,scale=sc,lo=B[i],hi=B[i+1],n=(r.b==i).sum(),eff=S[s][1][i],err=S[s][2][:,i].std(),matched=(r.fa&r.fb)[r.b==i].mean()))
            for u,v in (('real','digi'),('shared','digi'),('real','shared')):
                if u in S and v in S:
                    q=S[u][1]/S[v][1]; q0=np.where(np.isfinite(q)&(S[v][1]>.02),q,1); Z=S[u][2]/np.maximum(S[v][2],1e-9); Z=np.where(np.isfinite(Z)&(S[v][1]>.02),Z,1); Z=np.clip(Z,0,5); y=(f*q0).sum(); Y.append(dict(arm=a,scale=sc,ratio=f'{u}/{v}',value=y,err=(Z@f).std())); print(a,sc,u,'/',v,'%.3f +- %.3f'%(y,(Z@f).std()),q0.round(2))
    X=pd.DataFrame(X); print(X.round(3).to_string()); X.to_csv(O+'bench_eff.csv',index=False); pd.DataFrame(Y).to_csv(O+'bench_ratio.csv',index=False)
    for a in 'AC':
        for s in ('real','digi','shared'):
            if not os.path.exists(O+f'bench_{a}_{s}_s1.parquet'): continue
            r=getb(a,s); d=pd.read_parquet(O+f'bench_{a}_{s}_donors.parquet'); T0=tb(d.cand,d.e,[0]*len(d),a).set_index('event_id').tb if s!='shared' else None; r['i']=range(len(r)); q=r[(r.n==2)]; t=tb(q.cand,q.i,q.ftst,a); t=t.sort_values('event_id'); g=t.groupby('event_id'); m=g.agg(n=('tb','size'),t1=('tb','first'),t2=('tb','last'),q1=('qx','first'),xa=('p0x','first'),ya=('p0y','first'),xb=('p0x','last'),yb=('p0y','last')); m=m[m.n==2].join(r.set_index('i')[['a','b_','x0_a','y0_a','x0_b','y0_b','q_a','q_b','sep']]); dt=abs(m.t1-m.t2); o='%s %-6s pairs %4d |dt| 68%% %.0f 90%% %.0f ns, <120 %.3f, 240-480 %.3f'%(a,s,len(m),*np.percentile(dt,[68,90]),(dt<120).mean(),dt.between(240,480).mean())
            if T0 is not None:
                sw=(abs(m.xa-m.x0_b)+abs(m.ya-m.y0_b))<(abs(m.xa-m.x0_a)+abs(m.ya-m.y0_a)); D=np.where(sw,m.t2-m.t1,m.t1-m.t2); d0=(T0.reindex(m.a).to_numpy()-T0.reindex(m.b_).to_numpy()); o+=' | donors alone 68%% %.0f, <120 %.3f, 240-480 %.3f | shift by the overlay 68%% %.0f, >120 %.3f, 240-480 %.3f'%(np.nanpercentile(abs(d0),68),np.nanmean(abs(d0)<120),np.nanmean((abs(d0)>240)&(abs(d0)<480)),np.nanpercentile(abs(D-d0),68),np.nanmean(abs(D-d0)>120),np.nanmean((abs(D-d0)>240)&(abs(D-d0)<480)))
            print(o); w=(m.sep>40)
