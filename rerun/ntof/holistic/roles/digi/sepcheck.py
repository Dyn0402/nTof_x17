"""sepcheck.py -- separation of late two-track events by |dt| (match's time): prompt window, off-time window, and random pairs made from silent-arm tracks; per 1e5 tracked events"""
from bench_ana import *; rng=np.random.default_rng(1); H2=P+'/holistic/pairs/'; pr=pd.read_parquet(H2+'r2/own_pairs.parquet'); pr['arm']=pr.arm.astype(str); pr=pr[pr.ms.between(25,76)]; ON=pd.read_csv(H2+'r2/own_n.csv'); RT=pd.read_parquet(H2+'r2/rand_tracks.parquet'); RT['arm']=RT.arm.astype(str); E=np.array([0,12,24,40,80,120,180,260,400])
for a in 'AC':
    N=ON[(ON.K==a)&(ON.b>=6)&(ON.ntr>=1)].n.sum(); g=pr[pr.arm==a].groupby('ev').agg(n=('tb','size'),x1=('x_local','first'),x2=('x_local','last'),y1=('y_local','first'),y2=('y_local','last'),t1=('tb','first'),t2=('tb','last')); g=g[g.n==2]; g['s']=np.maximum(abs(g.x1-g.x2),abs(g.y1-g.y2)); g['dt']=abs(g.t1-g.t2); h=lambda q:np.histogram(g.s[q],E)[0]/N*1e5
    f,sm,_,w=simsep(a); FR=pd.read_csv(O+'sim_fraction.csv').query("arm==@a").frac.iloc[0]*1e3; m=np.histogram(sm,E,weights=w)[0]; m=m/m.sum()*FR
    s1=pr[pr.arm==a][['x_local','y_local']].to_numpy(); out={'|dt|<120':h(g.dt<120),'120-240':h(g.dt.between(120,240)),'>240':h(g.dt>240),'simulation (all dt)':m}
    for l,q in (('random, all tb',RT.arm==a),('random, tb>200',(RT.arm==a)&(RT.tb>200))): r=RT[q][['x_local','y_local']].to_numpy(); u,v=r[rng.integers(len(r),size=200000)],s1[rng.integers(len(s1),size=200000)]; hr=np.histogram(abs(u-v).max(1),E)[0]/2000; out[l+' [%]']=hr
    print(a,N); print(pd.DataFrame(out,index=[f'{x}-{y}' for x,y in zip(E,E[1:])]).round(1).T.to_string())
