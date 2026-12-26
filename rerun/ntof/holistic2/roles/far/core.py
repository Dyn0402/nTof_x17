"""core.py -- horizontal miss s of own-trigger late tracks (25-74 ms, cosmics subtracted) = capsule 12B simulation (measured pose) convolved with a Gaussian sigma (mm, shift free) + background with the measured shape of the A-C through-goers.
Returns sigma per arm, per plastic energy; then the same after removing a position map (median s per 25 mm cell from the other run half) and a per-acquisition offset.  -> core.csv"""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
E=np.arange(-160,160.1,2.); xc=(E[1:]+E[:-1])/2; Kp={'A':(38.55,42.87),'C':(71.22,68.25),'D':(45.64,58.01)}; COS={'A':.6804*.74,'C':.5905*.78,'D':.3228*.77}; T=11128.6
Z=pd.read_parquet('cache/sim_b12_moved.parquet'); Z=Z[(Z.tx.abs()<.5)&(Z.ty.abs()<.5)]
def bgshape():
    M=pd.read_parquet('../../holistic/tracks/cache/thru.parquet',columns=['col','cosmic','ms','sA','sC']); M=M[M.col&~M.cosmic&(M.ms>25)]; h=np.histogram(np.r_[M.sA,-M.sA],E)[0].astype(float); return gaussian_filter1d(h,6)
B=bgshape()
def fit(s,sim,cos=None):
    h=np.histogram(s,E)[0].astype(float); v=h+1; 
    if cos is not None: h=h-cos; 
    ssim=np.histogram(sim,np.arange(-200,200.1,1.))[0].astype(float); xs=np.arange(-199.5,200,1.)
    def mod(p):
        sg,m=abs(p[0]),p[1]; y=gaussian_filter1d(ssim,max(sg,.3)); f=np.interp(xc-m,xs,y); X=np.c_[f/f.sum(),B/B.sum()]; w=1/np.sqrt(v); c=np.linalg.lstsq(X*w[:,None],h*w,rcond=None)[0]; return X@c,c
    f=lambda p:(((h-mod(p)[0])**2/v).sum()) if abs(p[0])<40 else 1e12
    r=min((minimize(f,(a,np.median(s)),method='Nelder-Mead') for a in(5,12)),key=lambda r:r.fun); y,c=mod(r.x); fr=B/B.sum(); 
    return abs(r.x[0]),r.x[1],c[1]/c.sum(),r.fun/(len(xc)-4),c[1]*(1-0)
def data(a):
    d=pd.read_parquet(f'cache/base_{a}.parquet'); d=d[d.own&(d.ms<74)]; d['P']=d.pmv/np.array(Kp[a])[d.pb.clip(0,1)]; return d
def cosh(a,f=1.):
    o=pd.read_parquet(f'cache/off_trk_{a}.parquet',columns=['s']); h=np.histogram(o.s,E)[0]; return h/(633*300.6)*T*COS[a]/{'A':.6804,'C':.5905,'D':.3228}[a]*f
if __name__=='__main__':
    R=[]
    for a in 'ACD':
        d=data(a); z=Z[Z.a=='ABCD'.index(a)]; r=fit(d.s,z.s,cosh(a)); R.append((a,'all',len(d))+r); print(a,'all sigma %.1f shift %.1f bg %.4f chi2 %.1f'%r[:4])
        for lo,hi in ((3,3.7),(3.7,4.5),(4.5,5.5),(5.5,7),(7,10)):
            q=d[d.P.between(lo,hi)]; zz=z[z.P.between(lo,hi)]; r=fit(q.s,zz.s); R.append((a,f'P {lo}-{hi}',len(q))+r); print('   P',lo,hi,len(q),len(zz),'sigma %.1f shift %.1f bg %.4f chi2 %.1f'%r[:4],'sim s68 %.1f'%((zz.s.quantile(.84)-zz.s.quantile(.16))/2))
        # position map, other-half
        d['h']=(d.run//2)%2; d['c']=((d.x_local+200)//25).astype(int)*100+((d.y_local+200)//25).astype(int)
        k=d.s.abs()<50; mp=d[k].groupby(['h','c']).s.median(); d['m1']=pd.MultiIndex.from_arrays([1-d.h,d.c]).map(mp); tm=d[k].groupby('tag').s.median(); print('   map rms (weighted) %.1f mm, acquisition offsets: sd %.1f mm (stat ~%.1f)'%(np.nanstd(d.m1),tm.std(),1.25*17/np.sqrt(d[k].groupby('tag').size().mean())))
        s1=(d.s-d.m1).dropna(); s2=(d.s-d.m1-(d.tag.map(tm)-tm.median())).dropna()
        # the simulation has its own position dependence: apply the same map to it
        z=z.assign(xl=np.where(a=='A',1,-1)*0+0.); 
        for n,s in (('map removed',s1),('map + acquisition removed',s2)): r=fit(s,z.s,None); R.append((a,n,len(s))+r); print('  ',n,'sigma %.1f shift %.1f bg %.4f chi2 %.1f'%r[:4])
    pd.DataFrame(R,columns=['arm','sample','n','sigma_mm','shift_mm','bg_share','chi2dof','bg_n']).to_csv('core.csv',index=False)
