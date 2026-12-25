"""bench_why.py -- where the second track is lost in the overlays with > 80 mm separation: each donor leg looked for among the candidates (4 mm), then its pairing and gate"""
from bench_ana import *
O_=[]
for a in 'AC':
    for s in ('real','digi','shared'):
        r=getb(a,s); r=r[r.sep>80]; c=dict(n=len(r)); k={x:0 for x in('two','view not found','x and y paired crosswise','paired right, not gated','found, not paired','gated, fails cuts','other')}; ch=0; cq=[]
        for q in r.itertuples():
            cs=json.loads(q.cand or '[]'); f=lambda pl,v:[z for z in cs if z['plane']==pl and abs(z['p0']-v)<4]; D={n:(f('x',x),f('y',y)) for n,x,y in (('a',q.x0_a,q.y0_a),('b',q.x0_b,q.y0_b))}
            sel=lambda z:[w for w in z if (w.get('track_id') if w.get('track_id') is not None else -1)>=0]; ids={n:(sel(X),sel(Y)) for n,(X,Y) in D.items()}
            g=lambda n:ids[n][0] and ids[n][1] and ids[n][0][0]['track_id']==ids[n][1][0]['track_id']
            cross=any(ids[m][0] and ids[n][1] and ids[m][0][0]['track_id']==ids[n][1][0]['track_id'] for m,n in (('a','b'),('b','a')))
            if q.two: k['two']+=1; ch+=cross; continue
            if any(not X or not Y for X,Y in D.values()): k['view not found']+=1
            elif cross: k['x and y paired crosswise']+=1
            elif any(not g(n) for n in 'ab'): k['found, not paired']+=1
            elif any(not(ids[n][0][0]['track_gated'] and ids[n][1][0]['track_gated']) for n in 'ab'): k['paired right, not gated']+=1
            else: k['other']+=1
        O_.append(dict(arm=a,src=s,n=len(r),**{x:round(v/len(r),3) for x,v in k.items()},crossed_among_two=round(ch/max(k['two'],1),3)))
        d=pd.read_parquet(O+f'bench_{a}_{s}_donors.parquet'); C=[json.loads(c) for c in d.cand]; xq=np.array([[z['q_sum'] for z in sorted(c,key=lambda z:z['plane'])][:2] for c in C]); xt=np.array([[z['t0'] for z in sorted(c,key=lambda z:z['plane'])][:2] for c in C]); lr=np.log(xq[:,1]/xq[:,0]); dt=xt[:,1]-xt[:,0]; print(a,s,'donors: log(qy/qx) med %.2f half-68 %.2f; t0 y-x med %.0f half-68 %.0f ns'%(np.median(lr),np.diff(np.percentile(lr,[16,84]))[0]/2,np.median(dt),np.diff(np.percentile(dt,[16,84]))[0]/2),'q med %.0f'%d.q.median(), 'spread log q %.2f'%(np.diff(np.percentile(np.log(d.q),[16,84]))[0]/2))
X=pd.DataFrame(O_); print(X.to_string()); X.to_csv(O+'bench_loss.csv',index=False)
