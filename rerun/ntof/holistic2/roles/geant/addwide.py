"""addwide.py -- adds weights for a beam 1.2 x wider (about its centroid, as ref_yield/posefit.Model.dens) at the offset that the pose fit then prefers, (15.2,10.2), to dig/truth_*.parquet"""
import sys,numpy as np,pandas as pd; S='/media/ucla/work/ntof_pass2/holistic2/geant/'; sys.path.insert(0,S+'b12'); import beamweight as BW; mx,mz=-3.18,.22
for v in ('normal','heavy'):
    e=pd.read_parquet(S+f'dig/truth_{v}.parquet'); X,Zz=e.x-BW.CAP[0],e.z-BW.CAP[1]; NG=dict({(10.,4.5):31.2,(6.,0.):8.} if v=='normal' else {(10.,4.5):9.2}); N=sum(NG.values()); q=sum(n*BW.P(X-p[0],Zz-p[1]) for p,n in NG.items())/N
    d=BW.P((X-15.2-mx)/1.2+mx,(Zz-10.2-mz)/1.2+mz)/1.44; e['w_wide']=np.where(q>0,d/np.where(q>0,q,1),0); w=e.w_wide; print(v,'eff. stat %.2f, largest weight %.1f, share of the wrap density outside the points: '%(w.sum()**2/(w**2).sum()/len(w),w.max()))
    for a,i in (('A',2),('C',3)): m=e.arm==i; k=m&(e.kind=='pair'); print('  ',a,'pair %.3f +- %.3f %%'%(100*w[k].sum()/w[m].sum(),100*(w[k]**2).sum()**.5/w[m].sum()))
    e.to_parquet(S+f'dig/truth_{v}.parquet',index=False)
