"""ana.py ARM -- digitised electrons: share accepted by the gate cuts against the TRUE slope; measured minus true slope."""
import sys,json,re,numpy as np,pandas as pd
arm=sys.argv[1]; s=pd.read_parquet(f'dig/use_{arm}.parquet').set_index('event'); g=pd.read_parquet(f'dig/out_{arm}.parquet')
src=open('/media/ucla/work/ntof_pass2/holistic5/pairs3/ana12.py').read(); exec(src[src.index('def tr(js)'):src.index("T=[(r.event")])
T=[(r.event,[t for t in tr(r.cand) if ok(*t)]) for r in g.itertuples()]; m=s[['tu','tv']].abs().max(axis=1); FR={}
for i,(pl,u) in enumerate((('x','um'),('y','vm'))):
    p=np.array([(t[0][i]['p0'],s.loc[e,u],t[0][i]['tan_theta'],s.loc[e,'t'+u[0]]) for e,t in T if len(t)==1 and m[e]<.5]).T; b=max(((np.histogram(p[1]-q*p[0],np.arange(-420,420,2.))[0].max(),q) for q in (1,-1))); q=b[1]; h,ed=np.histogram(p[1]-q*p[0],np.arange(-420,420,2.)); c=ed[h.argmax()]+1; w=p[1]-q*p[0]; off=np.median(w[abs(w-c)<4]); k=abs(w-off)<8; FR[pl]=(q,off,np.sign(np.corrcoef(p[2][k],p[3][k])[0,1]))
R=[]
for e,t in T:
    z=s.loc[e]; r=dict(event=e,tu=z.tu,tv=z.tv,ke=z.ke,um=z.um,vm=z.vm,acc=False,mu=np.nan,mv=np.nan)
    for X,Y in t:
        dx=FR['x'][0]*X['p0']+FR['x'][1]-z.um; dy=FR['y'][0]*Y['p0']+FR['y'][1]-z.vm; L=8+35*max(0,m[e]-.5)
        if abs(dx)<L and abs(dy)<L: r.update(acc=True,mu=FR['x'][2]*X['tan_theta'],mv=FR['y'][2]*Y['tan_theta'],dx=dx,dy=dy); break
    R.append(r)
R=pd.DataFrame(R); R.to_parquet(f'dig/ev_{arm}.parquet'); R['m']=R[['tu','tv']].abs().max(axis=1); R['u']=R.tu.abs()>=R.tv.abs()
for nm,z in (('all',R),('steep view x',R[R.u]),('steep view y',R[~R.u])): print(arm,nm,z.groupby(pd.cut(z.m,[0,.25,.5,.6,.75,1,1.5,9]),observed=False).acc.agg(['size','mean']).round(3).T.to_string())
a=R[R.acc]; sg=np.sign(a.tu); 
for lo,hi in ((0,.25),(.25,.5),(.5,.75),(.75,1.),(1.,9)): q=a[(a.tu.abs()>=lo)&(a.tu.abs()<hi)]; print('  true |tu| %.2f-%.2f n %d measured |tu| (signed) 16/50/84:'%(lo,hi,len(q)),np.percentile(q.mu*np.sign(q.tu),[16,50,84]).round(2) if len(q)>5 else '')
for lo,hi in ((0,1.5),(1.5,3),(3,13)): q=a[(a.m<.5)&(a.ke>=lo)&(a.ke<hi)]; d=(q.mu-q.tu); print('  in-gate ke',lo,hi,len(q),'err x 68 % half width',round(float(np.percentile(abs(d-d.median()),68)),3) if len(q)>8 else '','> .25:',int((abs(d)>.25).sum()))
