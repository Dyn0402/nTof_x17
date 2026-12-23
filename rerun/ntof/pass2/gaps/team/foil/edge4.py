"""edge4.py -- column duration against distance to each of the four edges, D/A/C, n_TOF and bench, all events; local gap relative to the interior of the SAME strip of the edge (60-110 mm).
Hot strips: 5 mm bins of u (and v) whose event count exceeds 2.5x the median of their +-25 mm neighbourhood, or whose corr(X,Y)>0.5 fraction is < 0.6 of it, are removed; only cells with |Tx-Ty|<80 ns are printed. Segment = 100 mm along the edge."""
from fl import *; import bmap,map2; import pandas as pd
rng=np.random.default_rng(2); E=np.array([6,14,22,30,45,60,110]); SEG=[(-150,-50),(-50,50),(50,150)]
def hot(x,c,lo=-200,hi=200):
    e=np.arange(lo,hi+1,5.); a=np.histogram(x,e)[0]; b=np.histogram(x[c],e)[0]; bad=np.zeros(len(x),bool); i=np.digitize(x,e)-1
    for k in range(len(a)):
        n=np.r_[max(0,k-5):k,k+1:min(len(a),k+6)]; m=np.median(b[n]); f=np.median((b/np.maximum(a,1))[n])
        if b[k]>2.5*max(m,3) or (a[k]>20 and b[k]/a[k]<.6*f): bad|=i==k
    return bad
def ntof(arm):
    z=np.load(H/f'cos_{arm}.npz'); X,Y=z['x_S'].astype(float),z['y_S'].astype(float); sc=z['v_fit']/z['v_fit'].mean(); return X,Y,199.29-z['x_cen'],z['y_cen']-199.29,(z['x_sat']==0)&(z['y_sat']==0)&(z['x_nsig']>=4)&(z['y_nsig']>=4)
def bench(f):
    z=np.load(f,allow_pickle=True); k=lambda p:{(a,int(b)):i for i,(a,b) in enumerate(zip(z[f'{p}_tag'],z[f'{p}_eid']))}
    a,b=k('x'),k('y'); c=[q for q in a if q in b]; i=np.array([a[q] for q in c]); j=np.array([b[q] for q in c])
    return z['x_S'][i].astype(float),z['y_S'][j].astype(float),199.29-z['x_cen'][i],z['y_cen'][j]-199.29,~z['x_sat'][i].astype(bool)&~z['y_sat'][j].astype(bool)&(z['x_nsig'][i]>=4)&(z['y_nsig'][j]>=4)&(z['x_ncl'][i]==1)&(z['y_ncl'][j]==1)
def corr(X,Y):
    n=lambda S:(S-S.mean(1,keepdims=True))/np.maximum(S.std(1,keepdims=True),1e-9); return (n(X)*n(Y)).mean(1)
def run(arm,where,sets):
    out=[]; D=[]
    for s in sets:
        X,Y,u,v,ok=s; c=corr(X,Y)>.5; ok&=np.isfinite(u+v); X,Y,u,v,c=X[ok],Y[ok],u[ok],v[ok],c[ok]; g=c&~hot(u,c)&~hot(v,c)
        G=fitter(arm,X.shape[1]); X,Y=X[g]/X[g].max(1,keepdims=True),Y[g]/Y[g].max(1,keepdims=True); T0=np.mean([G.fit(np.median(q,0))[1] for q in (X,Y)]); D.append((X,Y,u[g],v[g],G,T0))
    T00=D[0][5]
    for lab,fd,fs in (('x=+200',lambda u,v:199.3-u,lambda u,v:v),('x=-200',lambda u,v:199.3+u,lambda u,v:v),('y=+200',lambda u,v:199.3-v,lambda u,v:u),('y=-200',lambda u,v:199.3+v,lambda u,v:u)):
        for lo,hi in SEG:
            r=[]
            for i in range(len(E)-1):
                num=den=n=ve=0
                for X,Y,u,v,G,T0 in D:
                    d,s=fd(u,v),fs(u,v); k=np.flatnonzero((d>=E[i])&(d<E[i+1])&(s>=lo)&(s<hi))
                    if len(k)<25: continue
                    tx,ty=[G.fit(np.median(q[k],0))[1] for q in (X,Y)]
                    if abs(tx-ty)>80 or not 450<tx<1450: continue
                    e=np.std([np.mean([G.fit(np.median(q[j],0))[1] for q in (X,Y)]) for j in (rng.choice(k,len(k)) for _ in range(12))])
                    w=1/max(e,3)**2; num+=w*(tx+ty)/2*T00/T0; den+=w; n+=len(k)
                r.append((num/den,den**-.5,n) if den else (np.nan,np.nan,0))
            out.append(dict(arm=arm,where=where,edge=lab,along=(lo+hi)//2,**{f'T{i}':q[0] for i,q in enumerate(r)},**{f'e{i}':q[1] for i,q in enumerate(r)},**{f'n{i}':q[2] for i,q in enumerate(r)}))
            print(f'{arm} {where:6s} {lab} {lo:4d}..{hi:4d}',' '.join('%5.0f+-%2.0f(%4d)'%q if np.isfinite(q[0]) else '       --     ' for q in r),flush=True)
    return out
print('bins mm from the active edge',E); O=[]; B=bmap.B; S2=H.parent/'skeptic/bench'
for arm in 'DCA': O+=run(arm,'nTOF',[ntof(arm)])
b={'D':sorted(B.glob('*/mx17_7/col.npz'))+sorted(S2.glob('*/mx17_7/col.npz')),'C':sorted(B.glob('*/mx17_6/col.npz')),'A':sorted(B.glob('*/mx17_3/col.npz'))}
for arm in 'DCA': O+=run(arm,'bench',[bench(f) for f in b[arm]])
pd.DataFrame(O).to_csv(H/'edge4.csv',index=False)
