"""profile of (data - simulation) of the pointing against x in 10 mm bins: does a straight line (source displacement) describe it? -> slope.csv"""
import sys,os; os.chdir('cb'); sys.path.insert(0,'.')
from c1 import nohole
from b1 import *
from scipy.stats import chi2 as C2
SM_=sims(X); O=[]
for a in 'ACD':
    D=239.6 if a!='D' else 239.1; d=data(a); d=d[d.E.between(3,9)]; q=model(SM_,a,'full',np.random.default_rng(7)); q=q[q.E.between(3,9)].copy(); q['tr']=(q.x-q.s*np.sqrt(1+q.tx**2))/D; d=nohole(d,a); q=nohole(q,a,True)
    ud=(d.x_local-L[a]*d.tanx).to_numpy(float); us=(q.x-L[a]*q.tr).to_numpy(float); ud=ud-np.median(ud); us=us-np.median(us); xd,xs=d.x_local.to_numpy(float),q.x.to_numpy(float); R=[]
    for lo in range(-95,95,10):
        i=(xd>=lo)&(xd<lo+10)&(abs(ud)<50); j=(xs>=lo)&(xs<lo+10)&(abs(us)<50)
        if i.sum()<800 or j.sum()<200: continue
        R.append((lo+5,np.median(ud[i])-np.median(us[j]),np.hypot(1.25*r68(ud[i])/i.sum()**.5,2*1.25*r68(us[j])/j.sum()**.5),i.sum(),j.sum()))
    R=np.array(R); 
    for n,k in (('all',R[:,0]>-999),('left',R[:,0]<0),('right',R[:,0]>0)):
        z=R[k]; c,V=np.polyfit(z[:,0]/100,z[:,1],1,w=1/z[:,2],cov='unscaled'); ch=(((z[:,1]-np.polyval(c,z[:,0]/100))/z[:,2])**2).sum(); nd=len(z)-2; print(a,n,'slope %.2f+-%.2f = %.1f+-%.1f mm, line chi2 %.1f/%d p %.1e; scaled error %.1f mm'%(c[0],V[0,0]**.5,c[0]*L[a]/100,V[0,0]**.5*L[a]/100,ch,nd,C2.sf(ch,nd),V[0,0]**.5*L[a]/100*max(1,(ch/nd)**.5)))
    print('  ',list(zip(R[:,0].astype(int).tolist(),R[:,1].round(1).tolist(),R[:,2].round(1).tolist()))); O.append(pd.DataFrame(R,columns=['x','diff','err','n_data','n_sim']).assign(arm=a))
pd.concat(O).to_csv('../slope.csv',index=False)
