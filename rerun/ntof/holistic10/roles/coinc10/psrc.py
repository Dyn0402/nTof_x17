"""psrc.py <3he|none> <seed> <N> -- single photons, flat .5-11 MeV (seed >= 50: 3-11 MeV, only points beyond .6 m), from fixed points, round robin over the points. points_<tg>.parquet (made once, seed 77): x y z t, class, weight w (captures x chance to steer; w = W/q per class)
 classes 3he: near (< .6 m), mid (.6-1.3 m), shell (new positions, uniform in the shell .5-1.3 m), h1 (1.3-3 m), h2 (> 3 m), cap (capsule); all not H. none: origins of the plastic clusters of ROOM1231 (rw = weight of the cluster)"""
import sys,os,numpy as np,pandas as pd
tg,sd,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/coinc10/run/'; f=f'points_{tg}.parquet'; RF='../refcap10/'
if not os.path.exists(f):
    r=np.random.default_rng(77); R=pd.read_parquet(f'{RF}room_{tg}.parquet'); R=R[(R.Z!=1)&(R[['p0','p1']].max(1)>2.8)]; R['D']=np.sqrt(R.x**2+R.y**2+R.z**2); O=[]; cl=lambda D:np.select([D<60,D<600,D<1300,D<3000],['cap','near','mid','h1'],'h2'); R['cl']=cl(R.D)
    if tg=='3he':
        P=pd.read_parquet(RF+'pts_3he.parquet'); P=P[P.Z!=1].reset_index(drop=True); P['D']=np.sqrt(P.x**2+P.y**2+P.z**2); P['cl']=cl(P.D); cell=lambda d,s:(np.floor(d.x/s).astype(int)*4000000+np.floor(d.y/s).astype(int)*2000+np.floor(d.z/s).astype(int))
        for c,k in(('cap',25),('near',130),('mid',110),('h1',110),('h2',70)):
            p=P[P.cl==c]; q=R[R.cl==c]; e0=q.w.sum()/p.W.sum(); i=cell(p,250.); a=(q.w.groupby(cell(q,250.)).sum().reindex(i.unique()).fillna(0)+.5*e0*p.W.groupby(i).sum())/p.W.groupby(i).sum(); g=(p.W*i.map(a)).to_numpy(); g/=g.sum(); j=r.choice(len(p),k,p=g); o=p.iloc[j][['x','y','z','t','Z','reg']].copy(); o['w']=p.W.to_numpy()[j]/(k*g[j]); o['cl']=c; O.append(o)
        k=110; u=(r.random(k)*(1300**3-500**3)+500**3)**(1/3); c=2*r.random(k)-1; h=2*np.pi*r.random(k); s=np.sqrt(1-c*c); O.append(pd.DataFrame(dict(x=u*s*np.cos(h),y=u*c,z=u*s*np.sin(h),t=5e6,Z=0,reg=-1,w=1.,cl='shell')))
    else:
        for c,k in(('near',90),('mid',70),('h1',80),('h2',50)): q=R[R.cl==c]; j=r.choice(len(q),k,p=(q.w/q.w.sum()).to_numpy()); O.append(q.iloc[j][['x','y','z','t','Z','reg']].assign(w=1/k,rw=q.w.sum(),cl=c))
    pd.concat(O,ignore_index=True).to_parquet(f); print('points made')
P=pd.read_parquet(f); r=np.random.default_rng(sd); n=len(P); OUT=sd>=50; sub=np.flatnonzero(P.cl.isin(['mid','shell','h1','h2'])) if OUT else np.arange(n); i=sub[np.arange(N)%len(sub)]; X=P[['x','y','z']].to_numpy()[i]; d=np.linalg.norm(X,axis=1); far=d>1300.; cm=np.where(far,np.sqrt(1-np.clip(1100./np.maximum(d,1300.),0,1)**2),-1.); inc=far&(r.random(N)<.85); u=r.random(N); c=np.where(inc,cm+(1-cm)*u,2*u-1); h=2*np.pi*r.random(N)
ax=-X/np.maximum(d,1e-6)[:,None]; q=np.where(np.abs(ax[:,[1]])<.9,[[0.,1.,0.]],[[1.,0.,0.]]); e1=np.cross(ax,q); e1/=np.linalg.norm(e1,axis=1)[:,None]; e2=np.cross(ax,e1); s=np.sqrt(np.maximum(1-c*c,0)); V=c[:,None]*ax+(s*np.cos(h))[:,None]*e1+(s*np.sin(h))[:,None]*e2
w=.5/np.where(far,.15/2+.85*(c>cm)/np.maximum(1-cm,1e-9),.5); E=r.uniform(3. if OUT else .5,11.,N); np.c_[X,P.t.to_numpy()[i],-np.ones(N),E,V].astype('<f4').tofile(f'{B}src_{tg}_{sd}.bin'); np.savez(f'{B}src_{tg}_{sd}.npz',w=w.astype('f4'),E=E.astype('f4'),pt=i.astype('i2')); print(tg,sd,N,'points',n)
