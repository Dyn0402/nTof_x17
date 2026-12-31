from model import *
h=pd.read_csv('/media/dylan/data/x17/holistic2/redo/code2/ntof_run_report/data/he3_pressure_5min.csv'); hu=pd.to_datetime(h.timestamp).values.astype('datetime64[s]').astype(float)-7200; k=(hu>1785050000)&(h.p_med_bar>450).values&(hu<1786346000); hp=h.p_med_bar.values[k]; hu=hu[k]
s=np.polyfit(hu-1785.7e6,hp,1); he=hp-np.polyval(s,hu-1785.7e6); print('capsule pressure slope bar/day',s[0]*86400,'residual quantiles',np.quantile(he,[.01,.16,.5,.84,.99]).round(2),'-> K at T/p*dp (ideal)',(np.quantile(he,[.01,.99])/hp.mean()*296).round(2))
E['He']=np.interp(U,hu,he)/hp.mean()*296
off=E.I.values<1e-3; b=np.histogram(hu,1)[0]
# mean capsule T against hours into the long pauses
P=pd.read_parquet('pulses.parquet').unix_ts.values; g=np.diff(P); i=np.where((g>4*3600)&(P[:-1]>1.785e9))[0]
for j in i: print('pause',pd.to_datetime(P[j]+7200,unit='s'),round(g[j]/3600,1),'He T [K]',[round(float(np.interp(P[j]+x*3600,U,E.He)),2) for x in(-1,0,.5,1,2,4,6,8,12,20) if x*3600<g[j]],'Tm',[round(float(np.interp(P[j]+x*3600,U,E.Tm)),2) for x in(-1,0,.5,1,2,4,6,8,12,20) if x*3600<g[j]],'P',[round(float(np.interp(P[j]+x*3600,U,E.P)),1) for x in(-1,0,4,8,20) if x*3600<g[j]])
cols=['P','To','Tm2','He','@_rs_imon']
print('--- joint fits: common env, own offsets')
def blk(q): return (q.u//21600).astype(int).values
res=[]
for a in 'ACD':
    A=get('off',a); B=get('on',a); 
    for nm,cc in (('P,To,Tm2',cols[:3]),('+He',cols[:4]),('+imon',cols)):
        out=[]
        for t1,t2 in itertools.combinations(TA,2):
            if t1>1.5 or t2<1.5 or t2>24: continue
            XA=X(A,cc,[t1,t2],a); XB=X(B,cc,[t1,t2],a); nA,nB=len(A),len(B)
            M=np.zeros((nA+nB,XA.shape[1]+1)); M[:nA,0]=1; M[nA:,1]=1; M[:nA,2:]=XA[:,1:]; M[nA:,2:]=XB[:,1:]
            q=pd.concat([A,B]); c,x,_=fit(q,M,False); out.append((x,t1,t2,c,M,q))
        x,t1,t2,c,M,q=min(out,key=lambda z:z[0]); r=q.r.values-M@c
        # separate amplitudes for on and off with the same tau
        M2=np.c_[M,M[:,-2:]*(np.arange(len(q))>=len(A))[:,None]]; c2,x2,_=fit(q,M2,False)
        c1,x1=c,x; K=c.copy(); 
        # block bootstrap
        bl=blk(q); ub=np.unique(bl); rng=np.random.default_rng(1); bs=[]
        w=1/q.e.values
        for _ in range(200):
            m=rng.choice(ub,len(ub)); cnt=pd.Series(m).value_counts(); ww=w*np.sqrt(pd.Series(bl).map(cnt).fillna(0).values); bs.append(np.linalg.lstsq(M*ww[:,None],q.r.values*ww,rcond=None)[0])
        bs=np.array(bs); e=bs.std(0)
        print(a,nm,f'chi2 {x:.0f}/{len(q)} tau {t1},{t2} A1 {c[-2]:.3f}+-{e[-2]:.3f} A2 {c[-1]:.3f}+-{e[-1]:.3f} sum {c[-2]+c[-1]:.3f}+-{(bs[:,-1]+bs[:,-2]).std():.3f} env {np.round(c[2:-2],4)} +- {np.round(e[2:-2],4)} | extra for on: {c2[-2]:.3f} {c2[-1]:.3f} chi2 {x2:.0f}')
        res.append((a,nm,x,t1,t2,c.tolist(),e.tolist()))
import json; json.dump(res,open('joint.json','w')); E.to_parquet('env2.parquet')
