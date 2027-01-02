"""r1.py -- reproduce refpoint: 4 old samples, births as drawn, his definition of s"""
from lib11 import *
D=det(); print({k:np.round(v,1).tolist() for k,v in D.items() if k[0] in 'MS'}); 
for a in 'AC': m=mucls(D['mu'],a); print('muons',a,len(m),'r68',round(r68(m.r),2),'core',round(gcore(m.r),2))
t=tracks(sorted(f[:-15] for f in glob.glob(W+'holistic8/refpoint/sim/*_tracks.parquet'))); rng=np.random.default_rng(1); R=[]
for a in 'ACD':
    d=data(a); d=d[clean(d.x,d.y,a)&d.E.between(3,9)]; ds=((d.x-D0[a]*d.tx)/np.sqrt(1+d.tx**2)).to_numpy()
    for m in('gas','point','full'):
        q=model(t,a,rng,det_=m); q=q[clean(q.x,q.y,a)&q.E.between(3,9)]; s=(q.s0+q.e).to_numpy(); w=ew(d.E,q.E,np.ones(len(q)),np.arange(3,9.1,1.)); f=fitw(ds,s,w); e=boot(ds,s,w,q.id,rng,8); R.append(dict(arm=a,model=m,n=len(ds),nsim=q.id.nunique(),mm=np.sign(f['V'])*abs(f['V'])**.5,**f,eSim=e)); print({k:round(v,2) if isinstance(v,float) else v for k,v in R[-1].items()},flush=True)
pd.DataFrame(R).to_csv('r1.csv',index=False)
