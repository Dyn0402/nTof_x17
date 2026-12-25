"""sim_ghost.py -- match each VIEW of a reconstructed track to the electron that made it, so that crossed x/y pairings (ghosts) are recognised."""
from lib import *; import json; from sim_pred import W,st,T,tr,ok
S=pd.read_parquet(W+'steps.parquet',columns=['eventID','trackID','armID','u','v','w','edep','file','ke']); S['eventID']=(S.file.str[-3:].astype(int)*10**6+S.eventID.to_numpy())*4+S.armID; S=S.drop(columns='file').sort_values('eventID'); idx=S.eventID.to_numpy(); sv=S[['trackID','u','v','w','edep','ke']].to_numpy(); D=pd.read_parquet('cache/sim_pairs_truth.parquet')
rows=[]
for a in 'AC':
    R=pd.read_parquet(W+f'b12_{a}.parquet',columns=['eventID','file','cand'])
    for eid,k,js in R.itertuples(index=False):
        i,j=np.searchsorted(idx,[eid,eid+1]); s=sv[i:j]; ids=np.unique(s[:,0]); g=[t for t in tr(js) if ok(*t)]; allv={'x':[],'y':[]}
        def m1(c,pl):
            r=abs((199.4-c['p0']+c['tan_theta']*(s[:,3]-35.1))-s[:,1]) if pl=='x' else abs((c['p0']-199.4-c['tan_theta']*(s[:,3]-35.1))-s[:,2])
            q,t=min((np.quantile(r[s[:,0]==t],.3),t) for t in ids); return t if q<8 else -1
        cc=json.loads(js) if isinstance(js,str) else []
        for pl in 'xy': allv[pl]=set(m1(c,pl) for c in cc if c['plane']==pl)-{-1}
        M=[(m1(x,'x'),m1(y,'y')) for x,y in g]
        rows.append(dict(arm=a,file=k,eventID=eid,n=len(g),good=len({x for x,y in M if x==y and x>=0}),ghost=sum(x!=y and x>=0 and y>=0 for x,y in M),noise=sum(x<0 or y<0 for x,y in M),nonoise=sum(x>=0 and y>=0 for x,y in M),nx=len(allv['x']),ny=len(allv['y'])))
Z=pd.DataFrame(rows); Z.to_parquet('cache/sim_ghost.parquet'); N={'lone':4000,'pair':2123,'near':1500}
for a in 'AC':
    z=Z[Z.arm==a]; den=sum(st[k]/T*((z.file==k)&(z.nonoise>=1)).sum()/N[k] for k in st)
    for lab,m in (('all reconstructed >=2',z.n>=2),('no noise-trigger leg >=2',z.nonoise>=2),('two good',z.good>=2),('with a crossed x/y pairing',(z.nonoise>=2)&(z.good<2))):
        c={k:int(((z.file==k)&m).sum()) for k in st}; print(a,lab,c,'%.3f +- %.3f %%'%(100*sum(st[k]/T*c[k]/N[k] for k in st)/den,100*sum((st[k]/T/N[k])**2*max(c[k],0) for k in st)**.5/den))
    q=z[z.file=='pair'].set_index('eventID').join(D[['sep','ke2']]); print(q.groupby(pd.cut(q.sep,[0,12,24,40,80,160,420]),observed=True).agg(N=('n','size'),n0=('n',lambda x:(x==0).mean()),n1=('n',lambda x:(x==1).mean()),n2=('n',lambda x:(x>=2).mean()),good2=('good',lambda x:(x>=2).mean()),ghost=('ghost',lambda x:(x>0).mean()),noise=('noise',lambda x:(x>0).mean()),both_views_seen=('nx',lambda x:(x>=2).mean()),y2=('ny',lambda x:(x>=2).mean())).round(3).to_string())
