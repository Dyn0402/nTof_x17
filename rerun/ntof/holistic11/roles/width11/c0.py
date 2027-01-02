"""c0.py -- capture tracks: smeared model of sim12 (2e8 27Al captures at captrk's points), births tilted to the moments of library G4LIB1231 (corrected slow beam) -> cap_{A,C}.parquet"""
from lib11 import *
import os
F=sorted(f[:-6] for f in glob.glob(W+'holistic4/pairs2/sim12/a12_*_n.txt')); L=[]
for i,f in enumerate(F):
    t=pd.read_parquet(f+'_tracks.parquet'); t=t[t.full&t.particle.isin(['e-','e+'])&t.arm.isin([2,3])&(t.tu.abs()<.7)&(t.tv.abs()<.7)]; t=t[t.groupby(['event','arm']).track.transform('size')==1]; A=pd.read_parquet(f+'_arms.parquet',columns=['event','arm','pL','pR','g0','g1','g2','g3']); e=pd.read_parquet(f+'_events.parquet',columns=['event','x','y','z']).rename(columns=dict(x='bx',y='by',z='bz')); t=t.merge(A,on=['event','arm']).merge(e,on='event'); t['id']=t.event.astype(int)+i*10_000_000; L.append(t[['id','arm','u','v','w','ke','tu','tv','pL','pR','g0','g1','g2','g3','bx','by','bz','ox','oy','oz','particle']])
t=pd.concat(L,ignore_index=True); print(len(F),'files, tracks',len(t))
mu=det()['mu']
T=pd.read_parquet(W+'holistic10/room10/lib_truth.parquet'); T=T[(T.vol=='He3Cap_Al')]; Y=T.cap_y+35; TX=(T.cap_x+14.78+.0489*Y)/5; TZ=(T.cap_z+9.51-.1594*Y)/5; TG=np.array([TX.mean(),TZ.mean(),(TX**2).mean(),(TZ**2).mean()]); print('library births rel. axis: dx,dz mean',(T.cap_x+14.78+.0489*Y).mean().round(2),(T.cap_z+9.51-.1594*Y).mean().round(2),'rms',(T.cap_x+14.78+.0489*Y).std().round(2),(T.cap_z+9.51-.1594*Y).std().round(2),'y',Y.mean().round(1),len(T))

for a in 'AC':
    rng=np.random.default_rng(31); q=model(t,a,rng,rep=3,L=LC[a]); Y=q.by.to_numpy(float); dx=q.bx+geo.C0[0]+15.2+.020*Y; dz=q.bz+geo.C0[2]+8.1-.111*Y
    G=np.stack([dx/5,dz/5,(dx/5)**2,(dz/5)**2],1); ok=(abs(G[:,:2]).max(1)<4); G=np.where(ok[:,None],G,0); p=np.zeros(4)      # exponential tilt to the first and second moments of the library's births
    for _ in range(60): w=np.exp(np.clip(G@p,-8,8))*ok; w/=w.sum(); m=w@G; C=(G*w[:,None]).T@G-np.outer(m,m); p=p+.7*np.linalg.solve(C,TG-m)
    q['w']=w/w.mean()
    q['yt']=q.y-LC[a]*q.ty+.23*np.hypot(17.,17.3/q.pb)*rng.normal(size=len(q))+35; q.to_parquet(f'cap_{a}.parquet'); print(a,len(q),q.id.nunique(),'births dx,dz before/after mean',dx.mean().round(2),dz.mean().round(2),np.average(dx,weights=q.w).round(2),np.average(dz,weights=q.w).round(2),'rms x',dx.std().round(2),np.sqrt(np.cov(dx,aweights=q.w)).round(2),'neff',(q.w.sum()**2/(q.w**2).sum()/3).round(0),'s width r68 E 3-9',r68((q.s0+q.e)[q.E.between(3,9)],q.w[q.E.between(3,9)]).round(2))
