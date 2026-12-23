from cc import *
z=np.load('out/s_dead.npz'); x=199.29-0; 
for p in 'xy':
    ok=(z[p+'_nsig']>=5)&(z[p+'_ncl']==1)&(z[p+'_smax']<3370); print(p,[(a,int((ok&(z['u']>=a)&(z['u']<a+50)).sum()),round(box(z[p+'_S'][ok&(z['u']>=a)&(z['u']<a+50)],'D')[1])) for a in range(-150,150,50) if (ok&(z['u']>=a)&(z['u']<a+50)).sum()>80],'pass by u',[round(ok[(z['u']>=a)&(z['u']<a+50)].mean(),2) for a in range(-150,150,50)])
